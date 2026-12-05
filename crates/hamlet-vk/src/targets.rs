//! Presenter-owned images backing the title's render targets, depth buffers and the
//! render targets it samples, keyed by [`RenderTargetDesc::key`].
//!
//! Every image has a *resting* layout it is in between uses (colour:
//! `SHADER_READ_ONLY_OPTIMAL`, so its bindless SRV slot is always valid; storage-capable
//! colour: `GENERAL`, so runs of dispatches need no layout transitions (m7 prep N rank 2,
//! `HAMLET_STORAGE_GENERAL=0` restores the old behaviour); sampled depth:
//! `DEPTH_STENCIL_READ_ONLY_OPTIMAL` (prep H §2.2, `HAMLET_DEPTH_SRV=0` turns depth SRVs off);
//! other depth: `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`). Within a frame the presenter moves an image to the
//! layout of its next use with one Sync2 barrier and returns it to rest before the frame
//! ends, so frames never depend on each other's layouts. Barriers are conservative
//! (`ALL_COMMANDS`, memory read|write on both sides): correct for every prior use.

use crate::VkContext;
use crate::frame::RenderTargetDesc;
use crate::textures::dxgi_texel_format;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Active [`RenderTargetPool`] instances; avoids growing [`RELEASED_TARGET_KEYS`] during headless
/// tests that never construct a presenter.
static ACTIVE_TARGET_POOLS: AtomicUsize = AtomicUsize::new(0);
/// Base keys (`ID3D12Resource*`) released by the frontend awaiting epoch-safe retirement.
static RELEASED_TARGET_KEYS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Strip `DEPTH_STORAGE_TAG`, `STENCIL_STORAGE_TAG`, and `mip_key` (`bits [59:56]`) tags
/// to recover the underlying `ID3D12Resource*` base key.
pub fn target_base_key(key: u64) -> u64 {
    const TAG_MASK: u64 = crate::frame::DEPTH_STORAGE_TAG
        | crate::frame::STENCIL_STORAGE_TAG
        | (0xFu64 << crate::frame::MIP_KEY_SHIFT);
    key & !TAG_MASK
}

/// Queue a released `ID3D12Resource` base key for deferred epoch-safe retirement in
/// [`RenderTargetPool`]. No-op when no `RenderTargetPool` is live.
pub fn queue_released_target(base_key: u64) {
    if base_key != 0 && ACTIVE_TARGET_POOLS.load(Ordering::Relaxed) > 0 {
        if let Ok(mut q) = RELEASED_TARGET_KEYS.lock() {
            q.push(base_key);
        }
    }
}

/// Drain base keys of `ID3D12Resource`s released since the last call.
pub fn take_released_targets() -> Vec<u64> {
    RELEASED_TARGET_KEYS
        .lock()
        .map(|mut q| std::mem::take(&mut *q))
        .unwrap_or_default()
}

/// Bindless descriptor slots owned by a retired [`TargetImage`] so the presenter can point them
/// back at default views before the underlying `VkImage`/`VkImageView` are destroyed.
#[derive(Debug, Default)]
pub struct RetiredTargetSlots {
    pub srv_index: u32,
    pub is_depth: bool,
    pub alias_slots: Vec<u32>,
    pub storage_alias_slots: Vec<u32>,
}

/// Exact breakdown of `DEVICE_LOCAL` VRAM committed by [`RenderTargetPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TargetVramBreakdown {
    pub total: u64,
    pub color_rt: u64,
    pub depth: u64,
    pub storage: u64,
    pub standin: u64,
    pub retired: u64,
    pub idle_bytes: u64,
}

/// Shared 1x1x6 cube-compatible black `(0, 0, 0, 0)` image in `SHADER_READ_ONLY_OPTIMAL` bound to
/// deferred (unwritten) colour/stencil target SRV slots until their first actual GPU use.
struct BlackDefault {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view_2d: vk::ImageView,
    view_2d_array: vk::ImageView,
    view_cube: vk::ImageView,
    alloc_bytes: u64,
}

/// Vulkan format of a render-target resource of DXGI `format` (`is_depth` selects the
/// depth interpretation of typeless formats).
pub fn vk_target_format(dxgi: u32, is_depth: bool) -> Option<vk::Format> {
    if is_depth {
        return Some(match dxgi {
            19 | 20 | 21 | 22 => vk::Format::D32_SFLOAT_S8_UINT,
            39 | 40 | 41 => vk::Format::D32_SFLOAT,
            // D24S8 is not universally renderable; D32S8 holds every D24S8 value exactly.
            44 | 45 | 46 | 47 => vk::Format::D32_SFLOAT_S8_UINT,
            53 | 55 => vk::Format::D16_UNORM,
            // Xbox D16_UNORM_S8_UINT family (typeless / depth / stencil views).
            118..=120 => vk::Format::D16_UNORM_S8_UINT,
            _ => return None,
        });
    }
    Some(match dxgi {
        27 => vk::Format::R8G8B8A8_UNORM, // R8G8B8A8_TYPELESS
        24 | 23 => vk::Format::A2B10G10R10_UNORM_PACK32,
        9 => vk::Format::R16G16B16A16_SFLOAT, // R16G16B16A16_TYPELESS
        90 | 92 => vk::Format::B8G8R8A8_UNORM, // B8G8R8A8 / B8G8R8X8 TYPELESS
        88 => vk::Format::B8G8R8A8_UNORM,     // B8G8R8X8_UNORM
        26 => vk::Format::B10G11R11_UFLOAT_PACK32,
        41 => vk::Format::R32_SFLOAT,
        34 => vk::Format::R16G16_SFLOAT,
        54 => vk::Format::R16_SFLOAT,
        16 => vk::Format::R32G32_SFLOAT,
        65 => vk::Format::A8_UNORM_KHR,
        d => match dxgi_texel_format(d) {
            Some(f) if !f.is_compressed() => f.vk,
            _ => return None,
        },
    })
}

/// Formats tried in order for a render target of DXGI `dxgi`: [`vk_target_format`] first,
/// then fallbacks for formats a device may not render to (`A8_UNORM` -> `R8_UNORM` sampled
/// as `(0, 0, 0, R)`; `B4G4R4A4` -> `R8G8B8A8_UNORM`). The image is presenter-owned, so a
/// wider fallback only changes precision, never what the title's memory holds.
pub fn target_format_candidates(dxgi: u32, is_depth: bool) -> Vec<vk::Format> {
    let mut v: Vec<vk::Format> = vk_target_format(dxgi, is_depth).into_iter().collect();
    if is_depth && (118..=120).contains(&dxgi) {
        v.push(vk::Format::D32_SFLOAT_S8_UINT); // D16S8 not renderable here
    }
    if !is_depth {
        match dxgi {
            65 => v.push(vk::Format::R8_UNORM),
            115 => v.push(vk::Format::R8G8B8A8_UNORM),
            _ => {}
        }
    }
    v
}

/// Numeric kind of a colour `VkFormat` for `VkClearColorValue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFormatKind {
    Float,
    Uint,
    Sint,
}

/// Classify colour `format` for choosing the active `VkClearColorValue` union member.
pub fn color_format_kind(format: vk::Format) -> ColorFormatKind {
    match format {
        vk::Format::R8_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R64_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32 => ColorFormatKind::Uint,
        vk::Format::R8_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R64_SINT
        | vk::Format::A2B10G10R10_SINT_PACK32 => ColorFormatKind::Sint,
        _ => ColorFormatKind::Float,
    }
}

/// Construct a `VkClearColorValue` from raw 32-bit lane bit patterns for `format`:
/// integer formats (`UINT` / `SINT`) take `uint32` / `int32` directly (preserving bit-cast
/// sentinels such as `0xFFFFFFFF` on `R32_UINT`), and float/normalized formats take `float32`.
pub fn clear_color_value(format: vk::Format, bits: [u32; 4]) -> vk::ClearColorValue {
    match color_format_kind(format) {
        ColorFormatKind::Uint => vk::ClearColorValue { uint32: bits },
        ColorFormatKind::Sint => vk::ClearColorValue { int32: bits.map(|b| b as i32) },
        ColorFormatKind::Float => vk::ClearColorValue { float32: bits.map(f32::from_bits) },
    }
}

/// 32-bit colour formats that may be reinterpreted for `SAMPLED` alias views
/// (e.g. an `R32_UINT` UAV sampled as `E5B9G9R9_UFLOAT_PACK32`, `R32_SFLOAT`, or
/// `B10G11R11_UFLOAT_PACK32`).
const ALIAS_FAMILY_32: &[vk::Format] = &[
    vk::Format::R32_UINT,
    vk::Format::R32_SINT,
    vk::Format::R32_SFLOAT,
    vk::Format::E5B9G9R9_UFLOAT_PACK32,
    vk::Format::B10G11R11_UFLOAT_PACK32,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R16G16_UNORM,
    vk::Format::R16G16_UINT,
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_UINT,
];

/// 64-bit colour formats that may be reinterpreted for `SAMPLED` alias views on `R32G32_*`.
const ALIAS_FAMILY_64: &[vk::Format] = &[
    vk::Format::R32G32_UINT,
    vk::Format::R32G32_SINT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R16G16B16A16_UNORM,
    vk::Format::R16G16B16A16_UINT,
    vk::Format::R16G16B16A16_SNORM,
];

/// 16-bit colour formats that may be reinterpreted for `SAMPLED` alias views on `R16_UINT`/`R16_SINT`.
const ALIAS_FAMILY_16: &[vk::Format] = &[
    vk::Format::R16_UINT,
    vk::Format::R16_SINT,
    vk::Format::R16_SFLOAT,
    vk::Format::R16_UNORM,
    vk::Format::R16_SNORM,
];

/// Sampled-view format-reinterpretation family for an image created with `base` format.
///
/// Restricted strictly to the 32-bit (`R32_*`, `B10G11R11`, `A2B10G10R10`), 64-bit
/// (`R32G32_*`), and 16-bit integer (`R16_UINT`/`R16_SINT`) families so standard un-aliased
/// targets (`R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, `R16G16B16A16_SFLOAT`, `R16_SFLOAT`) stay
/// non-mutable and retain hardware DCC compression.
pub fn sampled_alias_family(base: vk::Format) -> &'static [vk::Format] {
    match base {
        vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::A2B10G10R10_UNORM_PACK32 => ALIAS_FAMILY_32,
        vk::Format::R32G32_UINT | vk::Format::R32G32_SINT | vk::Format::R32G32_SFLOAT => ALIAS_FAMILY_64,
        vk::Format::R16_UINT | vk::Format::R16_SINT => ALIAS_FAMILY_16,
        _ => &[],
    }
}

/// Whether an image of `base` format supports creating a `SAMPLED`-only alias view of `alias`.
pub fn sampled_alias_compatible(base: vk::Format, alias: vk::Format) -> bool {
    base != alias && (sampled_alias_family(base).contains(&alias) || srgb_storage_twin(base) == Some(alias))
}

fn mutable_format_list_supported(
    vk: &VkContext,
    ty: vk::ImageType,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    formats: &[vk::Format],
) -> bool {
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(formats);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(ty)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        .push_next(&mut list);
    let mut props = vk::ImageFormatProperties2::default();
    unsafe { vk.instance.get_physical_device_image_format_properties2(vk.physical_device, &info, &mut props) }.is_ok()
}

/// Build the `VkImageFormatListCreateInfo` view-format list for an optimal image of `format`
/// (`ty`, `usage`), combining any pre-validated `extra_twins` (`srgb_storage_twin`,
/// `atomic64_twin`) with every `SAMPLED_IMAGE`-capable format in [`sampled_alias_family`].
/// Returns `[format]` (non-mutable) when no alias or twin formats apply.
pub(crate) fn supported_mutable_view_formats(
    vk: &VkContext,
    ty: vk::ImageType,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    extra_twins: &[vk::Format],
) -> Vec<vk::Format> {
    let mut base_list = vec![format];
    for &twin in extra_twins {
        if !base_list.contains(&twin) {
            base_list.push(twin);
        }
    }
    let mut extras = Vec::new();
    for &cand in sampled_alias_family(format) {
        if base_list.contains(&cand) || extras.contains(&cand) {
            continue;
        }
        let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, cand) };
        if props.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            extras.push(cand);
        }
    }
    if extras.is_empty() {
        return base_list;
    }
    let mut combined = base_list.clone();
    combined.extend_from_slice(&extras);
    if mutable_format_list_supported(vk, ty, format, usage, &combined) {
        return combined;
    }
    let mut accepted = base_list;
    for cand in extras {
        accepted.push(cand);
        if !mutable_format_list_supported(vk, ty, format, usage, &accepted) {
            accepted.pop();
        }
    }
    accepted
}

/// Swizzle of the sampled (bindless) view of a target stored in `format` for DXGI `dxgi`
/// (`None` = the attachment view is sampled as is).
fn sampled_swizzle(dxgi: u32, format: vk::Format) -> Option<vk::ComponentMapping> {
    (dxgi == 65 && format == vk::Format::R8_UNORM).then(|| crate::textures::texel_swizzle(65))
}

/// UNORM twin of an sRGB colour format: the format a UAV (storage view) of an sRGB target
/// uses. D3D12 has no typed sRGB UAVs, so the title's UAV names the UNORM format, and a UNORM
/// storage view writes the same raw bytes.
pub fn srgb_storage_twin(format: vk::Format) -> Option<vk::Format> {
    Some(match format {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
        _ => return None,
    })
}

/// 64-bit integer atomic storage twin of a 64bpp 2-channel format (`VK_EXT_shader_image_atomic_int64`).
/// RDNA 2 64-bit `image_atomic_*` (`dmask = 0x3` / `0xF`) targets 64bpp UAVs such as `R32G32_UINT`;
/// Vulkan only allows `STORAGE_IMAGE_ATOMIC` on `R64_UINT` (format-compatible 64-bit class).
pub fn atomic64_storage_format(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R32G32_UINT | vk::Format::R32G32_SINT | vk::Format::R32G32_SFLOAT => {
            Some(vk::Format::R64_UINT)
        }
        _ => None,
    }
}

/// `true` when the device can create a `MUTABLE_FORMAT | EXTENDED_USAGE` optimal image of
/// `format` (`ty`) with `usage` and the view-format list `[format, twin]`, where `twin` supports
/// `STORAGE_IMAGE | STORAGE_IMAGE_ATOMIC`.
pub(crate) fn mutable_atomic64_supported(
    vk: &VkContext,
    ty: vk::ImageType,
    format: vk::Format,
    twin: vk::Format,
    usage: vk::ImageUsageFlags,
) -> bool {
    let twin_props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, twin) };
    let need = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC;
    if !twin_props.optimal_tiling_features.contains(need) {
        return false;
    }
    let formats = [format, twin];
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(ty)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        .push_next(&mut list);
    let mut props = vk::ImageFormatProperties2::default();
    unsafe { vk.instance.get_physical_device_image_format_properties2(vk.physical_device, &info, &mut props) }.is_ok()
}

/// Usage of a colour target's attachment / sampled views (everything but `STORAGE`).
const COLOR_VIEW_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// `true` when the device can create a `MUTABLE_FORMAT | EXTENDED_USAGE` optimal 2D image of
/// `format` with `usage` and the view-format list `[format, twin]`.
fn mutable_storage_supported(vk: &VkContext, format: vk::Format, twin: vk::Format, usage: vk::ImageUsageFlags) -> bool {
    let twin_props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, twin) };
    if !twin_props.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
        return false;
    }
    let formats = [format, twin];
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        .push_next(&mut list);
    let mut props = vk::ImageFormatProperties2::default();
    unsafe { vk.instance.get_physical_device_image_format_properties2(vk.physical_device, &info, &mut props) }.is_ok()
}

/// Storage-capable colour targets rest in `GENERAL` (default on).
pub fn storage_rests_general() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_STORAGE_GENERAL").is_ok_and(|v| v == "0"))
}

/// Depth targets get `SAMPLED` usage and a depth-aspect SRV view (default on).
pub fn depth_srv_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_DEPTH_SRV").is_ok_and(|v| v == "0"))
}

/// Array layers a target image gets at most (D3D12 allows 2048; measured target arrays have
/// 3 or 6 layers: shadow cascades and cube faces).
pub const MAX_TARGET_LAYERS: u32 = 64;

pub(crate) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn max_mip_levels(w: u32, h: u32) -> u32 {
    (32 - w.max(h).max(1).leading_zeros()).max(1)
}

/// Key for extra `SAMPLED`-only views cached on a [`TargetImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetAliasKey {
    /// Format-reinterpreted and/or mip-subrange `SAMPLED`-only view of a colour target.
    FormatMip { dxgi_format: u32, first_mip: u16, mip_count: u16 },
    /// Stencil-aspect `SAMPLED`-only view of a depth-stencil target (`.g` = stencil uint8).
    Stencil,
}

/// Per-mip views of a multi-mip UAV target (`base_mip_level = mip`, `level_count = 1`).
#[derive(Debug, Clone, Copy)]
pub struct MipStorageViews {
    pub srv_2d: vk::ImageView,
    pub srv_2da: vk::ImageView,
    pub storage_2d: vk::ImageView,
    pub storage_2da: vk::ImageView,
    pub atomic64_2d: vk::ImageView,
    pub atomic64_2da: vk::ImageView,
}

pub struct TargetImage {
    pub desc: RenderTargetDesc,
    pub image: vk::Image,
    pub view: vk::ImageView,
    /// Swizzled, depth-aspect, or full-mip-chain view for sampling (else null -> `view`).
    pub sampled_view: vk::ImageView,
    /// Colour image created with `STORAGE` usage: `storage_view` is the mip-0 2D storage view
    /// (`view` itself when the format supports storage images; a UNORM view of a mutable sRGB
    /// image otherwise), `array_view` the mip-0 2D-array storage view.
    pub storage: bool,
    pub storage_view: vk::ImageView,
    pub array_view: vk::ImageView,
    /// `R64_UINT` storage views for 64-bit `image_atomic_*` on 64bpp targets (`R32G32_*`), or null.
    pub atomic64_view: vk::ImageView,
    pub atomic64_array_view: vk::ImageView,
    /// Storage goes through a UNORM view of a mutable sRGB image ([`srgb_storage_twin`]).
    pub storage_twin: Option<vk::Format>,
    memory: vk::DeviceMemory,
    /// Backing `VkDeviceMemory` allocation size in bytes (`reqs.size`).
    pub alloc_bytes: u64,
    /// Whether this target's `VkDeviceMemory` priority has been demoted (`1.0 -> 0.1`) while idle.
    priority_low: bool,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub aspect: vk::ImageAspectFlags,
    /// Layout at this point of command recording.
    pub layout: vk::ImageLayout,
    /// Depth image with `SAMPLED` usage: `sampled_view` is its depth-aspect SRV view.
    pub depth_sampled: bool,
    /// Image was created with `TRANSFER_SRC` usage (always true for colour targets).
    pub transfer_src: bool,
    /// Array layers of the image.
    pub layers: u32,
    /// Mip levels of the image (at least 1).
    pub mips: u32,
    /// Whether the Vulkan device enabled `VK_EXT_mesh_shader` (includes `MESH_SHADER_EXT` in narrow barriers).
    pub(crate) has_mesh: bool,
    /// Attachment views of layers `1..` (layer 0 is `view`), for RTVs / DSVs naming a slice.
    pub slice_views: Vec<vk::ImageView>,
    /// 2D-array SRV view over all mips and layers (binding 5), single aspect for depth.
    pub srv_array_view: vk::ImageView,
    /// Cube-array SRV view when `width == height && layers >= 6 && layers % 6 == 0` (binding 3).
    pub srv_cube_view: vk::ImageView,
    /// Allowed view formats from `VkImageFormatListCreateInfo` (`[format]` when non-mutable).
    pub view_formats: Vec<vk::Format>,
    /// Extra `SAMPLED`-only views `(2D, 2D-array)` (format/mip aliases and stencil SRV).
    pub alias_views: HashMap<TargetAliasKey, (vk::ImageView, vk::ImageView)>,
    /// Per-mip UAV views for multi-mip UAV targets (`mip > 0`).
    pub mip_storage_views: HashMap<u16, MipStorageViews>,
    /// Bindless sampled-only slots currently bound to alias views of this target.
    pub alias_slots: Vec<u32>,
    /// Bindless UAV (sampled + storage) slots currently bound to per-mip UAV views of this target.
    pub storage_alias_slots: Vec<u32>,
}

impl TargetImage {
    /// Whether this target's backing `VkDeviceMemory` is currently demoted to low priority (`0.1`).
    pub fn is_priority_low(&self) -> bool {
        self.priority_low
    }

    /// The view a shader samples (bindless slot).
    pub fn srv_view(&self) -> vk::ImageView {
        if self.sampled_view != vk::ImageView::null() { self.sampled_view } else { self.view }
    }

    pub fn is_depth(&self) -> bool {
        self.desc.is_depth
    }

    pub fn resting_layout(&self) -> vk::ImageLayout {
        if self.is_depth() {
            if self.depth_sampled { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL } else { vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL }
        } else if self.storage && storage_rests_general() {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        }
    }

    /// Layout the bindless SRV descriptor of this image names (its resting layout: shaders
    /// sample it only while it rests).
    pub fn srv_layout(&self) -> vk::ImageLayout {
        self.resting_layout()
    }

    /// Every mip and layer (transitions and init clears cover the whole image).
    pub fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange { aspect_mask: self.aspect, level_count: self.mips, layer_count: self.layers, ..color_range() }
    }

    /// Attachment view of array slice `slice` (clamped to the image).
    pub fn slice_view(&self, slice: u16) -> vk::ImageView {
        match slice as usize {
            0 => self.view,
            s => self.slice_views.get(s - 1).copied().unwrap_or(self.view),
        }
    }

    /// Build a narrow Sync2 layout-transition barrier to `to` (updating `self.layout`), or
    /// `None` when already in `to`.
    pub(crate) fn transition_barrier(&mut self, to: vk::ImageLayout) -> Option<vk::ImageMemoryBarrier2<'static>> {
        if self.layout == to {
            return None;
        }
        let (src_stage, src_access, _) = layout_sync_masks(self.layout, self.has_mesh);
        let (dst_stage, _, dst_access) = layout_sync_masks(to, self.has_mesh);
        let b = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(self.layout)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(self.range());
        self.layout = to;
        Some(b)
    }

    /// Build a narrow Sync2 same-layout execution/memory barrier for `self.layout` (used when
    /// rebinding an attachment in back-to-back dynamic-rendering passes without a layout flip).
    pub(crate) fn same_layout_barrier(&self) -> vk::ImageMemoryBarrier2<'static> {
        let (stage, src_access, dst_access) = layout_sync_masks(self.layout, self.has_mesh);
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(stage)
            .src_access_mask(src_access)
            .dst_stage_mask(stage)
            .dst_access_mask(dst_access)
            .old_layout(self.layout)
            .new_layout(self.layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(self.range())
    }

    /// Record a narrow Sync2 transition to `to` (no-op when already there).
    pub fn transition(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, to: vk::ImageLayout) {
        if let Some(b) = self.transition_barrier(to) {
            unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&[b])) };
        }
    }

    /// Make the image ready for a transfer write (clear): a layout transition, or, when it is
    /// already `TRANSFER_DST_OPTIMAL` (e.g. a second clear in a row), a narrow `COPY|CLEAR`
    /// write -> write barrier so the two writes are ordered (Sync Validation
    /// `SYNC-HAZARD-WRITE-AFTER-WRITE`, phase 3A-1).
    pub fn prepare_transfer_write(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            self.transition(device, cmd, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            return;
        }
        let b = [self.same_layout_barrier()];
        unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
    }

    /// Make the image ready for an attachment write (e.g. partial-rect `vkCmdClearAttachments`):
    /// transitions to `to`, or emits a narrow same-layout barrier when already in `to` so
    /// back-to-back writes are ordered under Sync Validation.
    pub fn prepare_attachment_write(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, to: vk::ImageLayout) {
        if self.layout != to {
            self.transition(device, cmd, to);
            return;
        }
        let b = [self.same_layout_barrier()];
        unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
    }
}

/// Shader stages that may sample or storage-access presenter targets.
pub(crate) fn shader_stages(has_mesh: bool) -> vk::PipelineStageFlags2 {
    let mut s = vk::PipelineStageFlags2::VERTEX_SHADER
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::COMPUTE_SHADER;
    if has_mesh {
        s |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
    }
    s
}

/// Symmetric per-layout Sync2 stage/access masks for [`TargetImage`] transitions.
/// Returns `(stage, src_access_on_exit, dst_access_on_enter)`.
/// Because `src_stage(L) == dst_stage(L)` for every defined layout `L`, execution dependency
/// chaining holds across arbitrary chains of transitions under VVL Sync Validation without
/// resorting to `ALL_COMMANDS`.
pub(crate) fn layout_sync_masks(
    layout: vk::ImageLayout,
    has_mesh: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::AccessFlags2) {
    let sh = shader_stages(has_mesh);
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::NONE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            sh,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        vk::ImageLayout::GENERAL => (
            sh | vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

/// Clamp D3D12 `[left, top, right, bottom]` clear rectangles to `extent` and drop empty rects.
fn clamp_clear_rects(rects: &[[i32; 4]], extent: vk::Extent2D) -> Vec<vk::ClearRect> {
    let (w, h) = (extent.width as i32, extent.height as i32);
    rects
        .iter()
        .filter_map(|&[l, t, r, b]| {
            let (l, t, r, b) = (l.clamp(0, w), t.clamp(0, h), r.clamp(0, w), b.clamp(0, h));
            (r > l && b > t).then_some(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: l, y: t },
                    extent: vk::Extent2D { width: (r - l) as u32, height: (b - t) as u32 },
                },
                base_array_layer: 0,
                layer_count: 1,
            })
        })
        .collect()
}

/// `true` if `rects` is a single rectangle covering the entire `extent`.
fn is_full_clear_rect(rects: &[vk::ClearRect], extent: vk::Extent2D) -> bool {
    rects.len() == 1
        && rects[0].rect.offset.x == 0
        && rects[0].rect.offset.y == 0
        && rects[0].rect.extent == extent
}

/// Owner of every target image. Must be dropped before the [`VkContext`].
pub struct RenderTargetPool {
    device: ash::Device,
    has_mesh: bool,
    images: HashMap<u64, TargetImage>,
    /// Keys created since the last [`RenderTargetPool::init_fresh`]: still `UNDEFINED`.
    fresh: Vec<u64>,
    /// Bindless sampled-only alias slots whose owning target was replaced (need resetting to default).
    replaced_alias_slots: Vec<u32>,
    /// Bindless UAV (sampled + storage) per-mip slots whose owning target was replaced.
    replaced_storage_alias_slots: Vec<u32>,
    /// Monotonic submission epoch incremented in [`Self::note_submitted`].
    /// Single-queue FIFO semantics: all submissions execute in order on the graphics queue, so
    /// once `retire_slot(slot)` observes `frames[slot].in_flight` signalled, every command buffer
    /// submitted at epoch `<= slot_epoch[slot]` has completed on the GPU.
    submit_epoch: u64,
    slot_epoch: [u64; crate::swapchain::FRAMES_IN_FLIGHT],
    completed_epoch: u64,
    /// Highest frame submit epoch in which each target key was referenced by `prepare_targets`.
    last_used_epoch: HashMap<u64, u64>,
    /// `(retire_after_epoch, old_target)` destroyed once `completed_epoch >= retire_after_epoch`.
    /// Stamping `max(submit_epoch, last_used_epoch) + 1` guarantees `old_target` outlives both the
    /// last frame that may reference it on the FIFO queue and the subsequent frame in which
    /// per-slot descriptor resets overwrite its slots across all `FRAMES_IN_FLIGHT` sets.
    retired: VecDeque<(u64, TargetImage)>,
    /// Shared 1x1x6 black `(0, 0, 0, 0)` image for deferred/retired colour/stencil SRVs.
    black_default: Option<BlackDefault>,
    /// Shared 1x1x6 white `(1, 1, 1, 1)` image for per-slot idle depth SRV resets.
    white_default: Option<BlackDefault>,
    /// Cumulative targets destroyed via epoch-safe retirement (diagnostic).
    pub retired_freed: u64,
}

unsafe impl Send for RenderTargetPool {}

impl RenderTargetPool {
    pub fn new(vk: &VkContext) -> Self {
        ACTIVE_TARGET_POOLS.fetch_add(1, Ordering::Relaxed);
        Self {
            device: vk.device.clone(),
            has_mesh: vk.ext_mesh_shader.is_some(),
            images: HashMap::new(),
            fresh: Vec::new(),
            replaced_alias_slots: Vec::new(),
            replaced_storage_alias_slots: Vec::new(),
            submit_epoch: 0,
            slot_epoch: [0; crate::swapchain::FRAMES_IN_FLIGHT],
            completed_epoch: 0,
            last_used_epoch: HashMap::new(),
            retired: VecDeque::new(),
            black_default: None,
            white_default: None,
            retired_freed: 0,
        }
    }

    /// Epoch that the upcoming `vkQueueSubmit2` will receive in [`Self::note_submitted`].
    pub fn next_submit_epoch(&self) -> u64 {
        self.submit_epoch.saturating_add(1)
    }

    /// Highest submission epoch known to have finished on the GPU via [`Self::retire_slot`].
    pub fn completed_epoch(&self) -> u64 {
        self.completed_epoch
    }

    /// Highest submission epoch recorded via [`Self::note_submitted`].
    pub fn submit_epoch(&self) -> u64 {
        self.submit_epoch
    }

    /// Record that target `key` is referenced by the frame being prepared for `epoch`.
    pub fn mark_used(&mut self, key: u64, epoch: u64) {
        self.last_used_epoch
            .entry(key)
            .and_modify(|e| *e = (*e).max(epoch))
            .or_insert(epoch);
    }

    /// Highest frame epoch in which `key` was marked used (`0` if never marked).
    pub fn last_used_epoch(&self, key: u64) -> u64 {
        self.last_used_epoch.get(&key).copied().unwrap_or(0)
    }

    /// Demote WDDM/Vulkan memory priority (`1.0 -> 0.1`) for idle targets that are NOT sampled
    /// via SRV/alias or bound as compute storage (so baked LUTs/probes/shadow atlases stay pinned
    /// at `1.0` in VRAM), and restore (`0.1 -> 1.0`) any previously demoted target when reused.
    /// Returns `(demoted, restored)`. No-op returning `(0, 0)` when
    /// `VK_EXT_pageable_device_local_memory` is unavailable.
    pub fn update_memory_priorities(&mut self, vk: &VkContext, idle_cutoff_epoch: u64) -> (usize, usize) {
        const STANDIN_MASK: u64 = crate::frame::DEPTH_STORAGE_TAG | crate::frame::STENCIL_STORAGE_TAG;
        let Some(ext) = &vk.ext_pageable_device_local_memory else {
            return (0, 0);
        };
        let mut demoted = 0usize;
        let mut restored = 0usize;
        for (&key, t) in &mut self.images {
            let last_used = self.last_used_epoch.get(&key).copied().unwrap_or(0);
            let is_standin = (key & STANDIN_MASK) != 0;
            let demotable = is_standin
                || (t.desc.srv_index == 0
                    && !t.storage
                    && t.alias_slots.is_empty()
                    && t.storage_alias_slots.is_empty());
            let is_idle = demotable && last_used > 0 && last_used < idle_cutoff_epoch;
            if is_idle && !t.priority_low {
                unsafe { (ext.fp().set_device_memory_priority_ext)(ext.device(), t.memory, 0.1) };
                t.priority_low = true;
                demoted += 1;
            } else if !is_idle && t.priority_low {
                unsafe { (ext.fp().set_device_memory_priority_ext)(ext.device(), t.memory, 1.0) };
                t.priority_low = false;
                restored += 1;
            }
        }
        (demoted, restored)
    }

    /// Restore a demoted target's backing `VkDeviceMemory` priority back to `1.0` when touched by
    /// `mark_used` / `prepare_targets`. O(1) no-op when not demoted.
    pub fn restore_priority_if_low(&mut self, vk: &VkContext, key: u64) {
        if let Some(t) = self.images.get_mut(&key)
            && t.priority_low
        {
            if let Some(ext) = &vk.ext_pageable_device_local_memory {
                unsafe { (ext.fp().set_device_memory_priority_ext)(ext.device(), t.memory, 1.0) };
            }
            t.priority_low = false;
        }
    }

    /// Return idle depth/stencil UAV stand-in `(key, desc)` pairs (`(key & (DEPTH_STORAGE_TAG |
    /// STENCIL_STORAGE_TAG)) != 0`) with `0 < last_used_epoch < idle_cutoff_epoch` and no extra
    /// alias views. Stand-ins are only ever valid when bracketed by `SyncDepthStorage`, which
    /// always re-materializes and populates them, whereas arbitrary attachment targets may retain
    /// contents read later by `CopyImage` or `LOAD` passes.
    pub fn idle_redeferrable_keys(&self, idle_cutoff_epoch: u64) -> Vec<(u64, RenderTargetDesc)> {
        const STANDIN_MASK: u64 = crate::frame::DEPTH_STORAGE_TAG | crate::frame::STENCIL_STORAGE_TAG;
        let mut out = Vec::new();
        for (&key, t) in &self.images {
            let last_used = self.last_used_epoch.get(&key).copied().unwrap_or(0);
            if last_used == 0 || last_used >= idle_cutoff_epoch {
                continue;
            }
            let is_standin = (key & STANDIN_MASK) != 0;
            if is_standin && t.alias_slots.is_empty() && t.storage_alias_slots.is_empty() {
                out.push((key, t.desc));
            }
        }
        out
    }

    /// Exact breakdown of `DEVICE_LOCAL` VRAM committed by [`RenderTargetPool`].
    pub fn vram_breakdown(&self, idle_cutoff_epoch: u64) -> TargetVramBreakdown {
        const STANDIN_MASK: u64 = crate::frame::DEPTH_STORAGE_TAG | crate::frame::STENCIL_STORAGE_TAG;
        let mut color_rt = 0u64;
        let mut depth = 0u64;
        let mut storage = 0u64;
        let mut standin = 0u64;
        let mut idle_bytes = 0u64;
        for (&key, t) in &self.images {
            if (key & STANDIN_MASK) != 0 {
                standin = standin.saturating_add(t.alloc_bytes);
            } else if t.is_depth() {
                depth = depth.saturating_add(t.alloc_bytes);
            } else if t.storage {
                storage = storage.saturating_add(t.alloc_bytes);
            } else {
                color_rt = color_rt.saturating_add(t.alloc_bytes);
            }
            let last_used = self.last_used_epoch.get(&key).copied().unwrap_or(0);
            if last_used > 0 && last_used < idle_cutoff_epoch {
                idle_bytes = idle_bytes.saturating_add(t.alloc_bytes);
            }
        }
        let retired: u64 = self.retired.iter().map(|(_, t)| t.alloc_bytes).sum();
        let defaults = self
            .black_default
            .as_ref()
            .map_or(0, |b| b.alloc_bytes)
            .saturating_add(self.white_default.as_ref().map_or(0, |w| w.alloc_bytes));
        let total = color_rt
            .saturating_add(depth)
            .saturating_add(storage)
            .saturating_add(standin)
            .saturating_add(retired)
            .saturating_add(defaults);
        TargetVramBreakdown {
            total,
            color_rt,
            depth,
            storage,
            standin,
            retired,
            idle_bytes,
        }
    }

    /// Total `DEVICE_LOCAL` VRAM currently committed by [`RenderTargetPool`].
    pub fn vram_bytes(&self) -> u64 {
        self.vram_breakdown(0).total
    }

    /// Record that frame `slot` has been submitted to the GPU queue.
    pub fn note_submitted(&mut self, slot: usize) {
        self.submit_epoch += 1;
        if let Some(ep) = self.slot_epoch.get_mut(slot) {
            *ep = self.submit_epoch;
        }
    }

    /// Frame `slot` finished on the GPU: advance `completed_epoch` and destroy any retired
    /// targets whose `retire_after_epoch <= completed_epoch`.
    pub fn retire_slot(&mut self, slot: usize) {
        if let Some(&ep) = self.slot_epoch.get(slot) {
            self.completed_epoch = self.completed_epoch.max(ep);
        }
        while self.retired.front().is_some_and(|(ep, _)| *ep <= self.completed_epoch) {
            if let Some((_, t)) = self.retired.pop_front() {
                unsafe { destroy_target(&self.device, &t) };
                self.retired_freed += 1;
            }
        }
    }

    /// Number of retired target images awaiting GPU completion.
    pub fn retired_len(&self) -> usize {
        self.retired.len()
    }

    /// Retire live target `key` (if present) for single-queue FIFO epoch-safe destruction:
    /// stamped with `max(submit_epoch, last_used_epoch) + 1` so `old` stays alive until every
    /// submitted frame that could reference it AND the follow-up descriptor-reset frame complete.
    /// Returns its bindless slots and `after_epoch = max(submit_epoch, last_used_epoch)` so the
    /// presenter can reset descriptors safely without racing in-flight command buffers.
    pub fn retire_key(&mut self, key: u64) -> Option<(RetiredTargetSlots, u64)> {
        let old = self.images.remove(&key)?;
        self.fresh.retain(|k| *k != key);
        let last_used = self.last_used_epoch.remove(&key).unwrap_or(0);
        let after_epoch = self.submit_epoch.max(last_used);
        let slots = RetiredTargetSlots {
            srv_index: old.desc.srv_index,
            is_depth: old.desc.is_depth,
            alias_slots: old.alias_slots.clone(),
            storage_alias_slots: old.storage_alias_slots.clone(),
        };
        let retire_after = after_epoch.saturating_add(1);
        self.retired.push_back((retire_after, old));
        Some((slots, after_epoch))
    }

    /// Retire every live target derived from `ID3D12Resource*` `base_key` (the base target, its
    /// depth/stencil UAV stand-ins, and any per-mip raw-block UAV images).
    pub fn retire_by_base_key(&mut self, base_key: u64) -> Vec<(u64, RetiredTargetSlots, u64)> {
        let matching: Vec<u64> = self
            .images
            .keys()
            .copied()
            .filter(|&k| target_base_key(k) == base_key)
            .collect();
        let mut out = Vec::with_capacity(matching.len());
        for k in matching {
            if let Some((slots, after_epoch)) = self.retire_key(k) {
                out.push((k, slots, after_epoch));
            }
        }
        out
    }

    /// Return the already-created 1x1x6 black default views `(2D, 2DArray, Cube)`, if initialised.
    pub fn black_default_views(&self) -> Option<(vk::ImageView, vk::ImageView, vk::ImageView)> {
        self.black_default.as_ref().map(|b| (b.view_2d, b.view_2d_array, b.view_cube))
    }

    /// Return the already-created 1x1x6 white default views `(2D, 2DArray, Cube)`, if initialised.
    pub fn white_default_views(&self) -> Option<(vk::ImageView, vk::ImageView, vk::ImageView)> {
        self.white_default.as_ref().map(|w| (w.view_2d, w.view_2d_array, w.view_cube))
    }

    /// Lazily create and return the shared 1x1x6 black `(0, 0, 0, 0)` views `(2D, 2DArray, Cube)`
    /// permanently in `SHADER_READ_ONLY_OPTIMAL`.
    pub fn ensure_black_default(&mut self, vk: &VkContext) -> Result<(vk::ImageView, vk::ImageView, vk::ImageView)> {
        if let Some(b) = &self.black_default {
            return Ok((b.view_2d, b.view_2d_array, b.view_cube));
        }
        let b = self.create_solid_default(vk, [0.0; 4], "hamlet.target.black_default")?;
        let views = (b.view_2d, b.view_2d_array, b.view_cube);
        self.black_default = Some(b);
        Ok(views)
    }

    /// Lazily create and return the shared 1x1x6 white `(1, 1, 1, 1)` views `(2D, 2DArray, Cube)`
    /// permanently in `SHADER_READ_ONLY_OPTIMAL` (used for per-slot idle depth SRV resets).
    pub fn ensure_white_default(&mut self, vk: &VkContext) -> Result<(vk::ImageView, vk::ImageView, vk::ImageView)> {
        if let Some(w) = &self.white_default {
            return Ok((w.view_2d, w.view_2d_array, w.view_cube));
        }
        let w = self.create_solid_default(vk, [1.0; 4], "hamlet.target.white_default")?;
        let views = (w.view_2d, w.view_2d_array, w.view_cube);
        self.white_default = Some(w);
        Ok(views)
    }

    fn create_solid_default(&self, vk: &VkContext, rgba: [f32; 4], name: &str) -> Result<BlackDefault> {
        let d = &self.device;
        let fmt = vk::Format::R8G8B8A8_UNORM;
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .mip_levels(1)
            .array_layers(6)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { d.create_image(&info, None) }.with_context(|| format!("vkCreateImage ({name})"))?;
        let mut memory = vk::DeviceMemory::null();
        let mut view_2d = vk::ImageView::null();
        let mut view_2d_array = vk::ImageView::null();
        let mut view_cube = vk::ImageView::null();
        let mut alloc_bytes = 0u64;
        let res = (|| -> Result<()> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            alloc_bytes = reqs.size;
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
            if vk.caps.has_pageable_device_local_memory {
                alloc = alloc.push_next(&mut prio);
            }
            memory = unsafe { d.allocate_memory(&alloc, None) }.with_context(|| format!("vkAllocateMemory ({name})"))?;
            unsafe { d.bind_image_memory(image, memory, 0) }.with_context(|| format!("vkBindImageMemory ({name})"))?;
            let range_1 = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let range_6 = vk::ImageSubresourceRange { layer_count: 6, ..range_1 };
            view_2d = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(fmt).subresource_range(range_1),
                    None,
                )
            }
            .with_context(|| format!("vkCreateImageView ({name} 2D)"))?;
            view_2d_array = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(fmt).subresource_range(range_6),
                    None,
                )
            }
            .with_context(|| format!("vkCreateImageView ({name} 2D array)"))?;
            view_cube = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::CUBE_ARRAY).format(fmt).subresource_range(range_6),
                    None,
                )
            }
            .with_context(|| format!("vkCreateImageView ({name} cube)"))?;
            // Transition once to SHADER_READ_ONLY_OPTIMAL with `rgba` texels.
            let cp = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(vk.queue_families.graphics_compute)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
            }
            .with_context(|| format!("vkCreateCommandPool ({name})"))?;
            let init_res = (|| -> Result<()> {
                let cmd = unsafe {
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(cp)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                }?[0];
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range_6)];
                let to_ro = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(shader_stages(self.has_mesh))
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range_6)];
                let val = vk::ClearColorValue { float32: rgba };
                unsafe {
                    d.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )?;
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
                    d.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &val, &[range_6]);
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_ro));
                    d.end_command_buffer(cmd)?;
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd)
            })();
            unsafe { d.destroy_command_pool(cp, None) };
            init_res
        })();
        if let Err(e) = res {
            unsafe {
                if view_cube != vk::ImageView::null() {
                    d.destroy_image_view(view_cube, None);
                }
                if view_2d_array != vk::ImageView::null() {
                    d.destroy_image_view(view_2d_array, None);
                }
                if view_2d != vk::ImageView::null() {
                    d.destroy_image_view(view_2d, None);
                }
                d.destroy_image(image, None);
                if memory != vk::DeviceMemory::null() {
                    d.free_memory(memory, None);
                }
            }
            return Err(e);
        }
        vk.set_object_name(image, name);
        Ok(BlackDefault { image, memory, view_2d, view_2d_array, view_cube, alloc_bytes })
    }

    pub(crate) fn has_mesh(&self) -> bool {
        self.has_mesh
    }

    /// Drain bindless sampled slots that belonged to replaced target images.
    pub fn take_replaced_alias_slots(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.replaced_alias_slots)
    }

    /// Drain bindless UAV (sampled + storage) slots that belonged to replaced multi-mip target images.
    pub fn take_replaced_storage_alias_slots(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.replaced_storage_alias_slots)
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    pub fn get(&self, key: u64) -> Option<&TargetImage> {
        self.images.get(&key)
    }

    /// Keys of every target image.
    pub fn keys(&self) -> Vec<u64> {
        self.images.keys().copied().collect()
    }

    pub fn get_mut(&mut self, key: u64) -> Option<&mut TargetImage> {
        self.images.get_mut(&key)
    }

    /// Create the image for `desc` unless it exists with the same shape. Returns `true` when
    /// a new image was created (its view then needs writing into the bindless set).
    pub fn ensure(&mut self, vk: &VkContext, desc: &RenderTargetDesc) -> Result<bool> {
        let want_mips = desc.mip_levels().min(max_mip_levels(desc.width, desc.height));
        if let Some(t) = self.images.get(&desc.key) {
            let same = t.desc.width == desc.width
                && t.desc.height == desc.height
                && t.desc.dxgi_format == desc.dxgi_format
                && t.desc.is_depth == desc.is_depth
                && t.layers == desc.layers().min(MAX_TARGET_LAYERS)
                && t.mips == want_mips;
            if same {
                return Ok(false);
            }
            // The key (a resource pointer) was reused for a different resource: retire the old
            // image epoch-safely (no `device_wait_idle` stall). Under single-queue FIFO ordering,
            // `max(submit_epoch, last_used) + 1` ensures every in-flight frame that referenced `old`
            // and the follow-up descriptor-reset frame finish before `destroy_target` runs.
            let old = self.images.remove(&desc.key).expect("present above");
            let last_used = self.last_used_epoch.remove(&desc.key).unwrap_or(0);
            self.replaced_alias_slots.extend_from_slice(&old.alias_slots);
            self.replaced_storage_alias_slots.extend_from_slice(&old.storage_alias_slots);
            self.retired.push_back((self.submit_epoch.max(last_used).saturating_add(1), old));
            self.fresh.retain(|k| *k != desc.key);
        }
        if desc.width == 0 || desc.height == 0 || desc.width > 16384 || desc.height > 16384 {
            bail!("render target 0x{:x} has unusable extent {}x{}", desc.key, desc.width, desc.height);
        }
        let candidates = target_format_candidates(desc.dxgi_format, desc.is_depth);
        if candidates.is_empty() {
            bail!("unsupported render-target DXGI format {} (depth={})", desc.dxgi_format, desc.is_depth);
        }
        let feature = if desc.is_depth {
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            // Colour targets are cleared with vkCmdClearColorImage and blitted to the swapchain.
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST
        };
        let format = candidates
            .iter()
            .copied()
            // A8_UNORM_KHR is a VK_KHR_maintenance5 format: only valid with it enabled.
            .filter(|f| *f != vk::Format::A8_UNORM_KHR || vk.caps.has_maintenance5)
            .find(|f| {
                let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, *f) };
                props.optimal_tiling_features.contains(feature)
            })
            .with_context(|| format!("no format in {candidates:?} has {feature:?} with optimal tiling (DXGI {})", desc.dxgi_format))?;
        // Colour targets a compute shader may write through a UAV get STORAGE usage when the
        // format allows it (`shaderStorageImageWriteWithoutFormat` covers the typeless access).
        let native_storage = !desc.is_depth && {
            let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, format) };
            props.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
        };
        // sRGB formats have no storage support: a mutable image with a UNORM storage view.
        let storage_twin = if desc.is_depth || native_storage || std::env::var("HAMLET_NO_SRGB_STORAGE").is_ok_and(|v| v == "1") {
            None
        } else {
            srgb_storage_twin(format)
                .filter(|&twin| mutable_storage_supported(vk, format, twin, COLOR_VIEW_USAGE | vk::ImageUsageFlags::STORAGE))
        };
        let storage = native_storage || storage_twin.is_some();
        let atomic64_twin = if !desc.is_depth && native_storage && storage_twin.is_none() && vk.caps.has_image_int64_atomics {
            atomic64_storage_format(format).filter(|&twin| {
                mutable_atomic64_supported(
                    vk,
                    vk::ImageType::TYPE_2D,
                    format,
                    twin,
                    COLOR_VIEW_USAGE | vk::ImageUsageFlags::STORAGE,
                )
            })
        } else {
            None
        };
        // Depth SRVs (prep H §2.2): SAMPLED where the format allows it (D16 / D32 / D32S8 /
        // D16S8 on the RX 7800 XT, measured).
        let depth_sampled = desc.is_depth && depth_srv_enabled() && {
            let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, format) };
            props.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        };
        let (usage, aspect, transfer_src) = if desc.is_depth {
            let aspect = if crate::pipeline::has_stencil(format) {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, format) };
            let can_src = props.optimal_tiling_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC);
            let mut u = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST;
            if can_src {
                u |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            if depth_sampled {
                u |= vk::ImageUsageFlags::SAMPLED;
            }
            (u, aspect, can_src)
        } else {
            let mut u = vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            if storage {
                u |= vk::ImageUsageFlags::STORAGE;
            }
            (u, vk::ImageAspectFlags::COLOR, true)
        };
        let d = &self.device;
        let extent = vk::Extent2D { width: desc.width, height: desc.height };
        let layers = desc.layers().min(MAX_TARGET_LAYERS);
        let mips = want_mips;
        let all_layers_mip0 = |aspect_mask| vk::ImageSubresourceRange { aspect_mask, layer_count: layers, ..color_range() };
        let all_mips_all_layers = |aspect_mask| vk::ImageSubresourceRange { aspect_mask, level_count: mips, layer_count: layers, ..color_range() };
        let extra_twins: Vec<vk::Format> = storage_twin.into_iter().chain(atomic64_twin).collect();
        let view_formats = if desc.is_depth {
            vec![format]
        } else {
            supported_mutable_view_formats(vk, vk::ImageType::TYPE_2D, format, usage, &extra_twins)
        };
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let cube_compat = extent.width == extent.height && layers >= 6 && layers % 6 == 0;
        let mut create_flags = if cube_compat { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() };
        let mut info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if view_formats.len() > 1 {
            create_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            info = info.push_next(&mut format_list);
        }
        info = info.flags(create_flags);
        let image = unsafe { d.create_image(&info, None) }.context("vkCreateImage (render target)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut alloc_bytes = 0u64;
        let mut sampled_view = vk::ImageView::null();
        let mut array_view = vk::ImageView::null();
        let mut storage_view = vk::ImageView::null();
        let mut atomic64_view = vk::ImageView::null();
        let mut atomic64_array_view = vk::ImageView::null();
        let mut slice_views: Vec<vk::ImageView> = Vec::new();
        let mut srv_array_view = vk::ImageView::null();
        let mut srv_cube_view = vk::ImageView::null();
        let res = (|| -> Result<vk::ImageView> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            alloc_bytes = reqs.size;
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            let is_standin = desc.key & (crate::frame::DEPTH_STORAGE_TAG | crate::frame::STENCIL_STORAGE_TAG) != 0;
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(if is_standin { 0.8 } else { 1.0 });
            let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty);
            if vk.caps.has_pageable_device_local_memory {
                alloc = alloc.push_next(&mut prio);
            }
            memory = unsafe { d.allocate_memory(&alloc, None) }.context("vkAllocateMemory (render target)")?;
            unsafe { d.bind_image_memory(image, memory, 0) }.context("vkBindImageMemory (render target)")?;
            // Sampling a depth image is not wired up: its view covers the attachment aspects.
            // Views of a mutable sRGB image leave out STORAGE (the sRGB format has no storage
            // feature, VUID-VkImageViewCreateInfo-usage-02275).
            let mut color_usage = vk::ImageViewUsageCreateInfo::default().usage(COLOR_VIEW_USAGE);
            let mut view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, ..color_range() });
            if storage_twin.is_some() {
                view_info = view_info.push_next(&mut color_usage);
            }
            let view = unsafe { d.create_image_view(&view_info, None) }.context("vkCreateImageView (render target)")?;
            if depth_sampled {
                // A sampled view of a depth/stencil image names one aspect
                // (VUID-VkDescriptorImageInfo-imageView-01976).
                let mut srv_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
                let dv = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, level_count: mips, ..color_range() })
                    .push_next(&mut srv_usage);
                match unsafe { d.create_image_view(&dv, None) } {
                    Ok(v) => sampled_view = v,
                    Err(e) => {
                        unsafe { d.destroy_image_view(view, None) };
                        bail!("vkCreateImageView (depth SRV) failed: {e}");
                    }
                }
            } else if !desc.is_depth && (mips > 1 || sampled_swizzle(desc.dxgi_format, format).is_some()) {
                let mut srv_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
                let mut sv = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, level_count: mips, ..color_range() })
                    .push_next(&mut srv_usage);
                if let Some(components) = sampled_swizzle(desc.dxgi_format, format) {
                    sv = sv.components(components);
                }
                match unsafe { d.create_image_view(&sv, None) } {
                    Ok(v) => sampled_view = v,
                    Err(e) => {
                        unsafe { d.destroy_image_view(view, None) };
                        bail!("vkCreateImageView (render target, sampled) failed: {e}");
                    }
                }
            }
            // Per-slice attachment views (prep H §2.2 step 8) and the 2D-array SRV view.
            for s in 1..layers {
                let r = vk::ImageSubresourceRange { aspect_mask: aspect, base_array_layer: s, ..color_range() };
                match unsafe { d.create_image_view(&view_info.subresource_range(r), None) } {
                    Ok(v) => slice_views.push(v),
                    Err(e) => bail!("vkCreateImageView (render target, slice {s}) failed: {e}"),
                }
            }
            if !desc.is_depth || depth_sampled {
                let srv_aspect = if desc.is_depth { vk::ImageAspectFlags::DEPTH } else { aspect };
                let mut srv_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
                let mut av = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                    .format(format)
                    .subresource_range(all_mips_all_layers(srv_aspect))
                    .push_next(&mut srv_usage);
                if let Some(components) = sampled_swizzle(desc.dxgi_format, format) {
                    av = av.components(components);
                }
                match unsafe { d.create_image_view(&av, None) } {
                    Ok(v) => srv_array_view = v,
                    Err(e) => bail!("vkCreateImageView (render target, 2D-array SRV) failed: {e}"),
                }
                if cube_compat {
                    let cv = av.view_type(vk::ImageViewType::CUBE_ARRAY);
                    match unsafe { d.create_image_view(&cv, None) } {
                        Ok(v) => srv_cube_view = v,
                        Err(e) => bail!("vkCreateImageView (render target, cube-array SRV) failed: {e}"),
                    }
                }
            }
            if storage {
                let mut storage_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
                let mut sv_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(storage_twin.unwrap_or(format))
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, ..color_range() });
                if storage_twin.is_some() {
                    sv_info = sv_info.push_next(&mut storage_usage);
                }
                let cleanup = |d: &ash::Device, extra: &[vk::ImageView]| unsafe {
                    d.destroy_image_view(view, None);
                    for &v in extra.iter().chain([&sampled_view]) {
                        if v != vk::ImageView::null() {
                            d.destroy_image_view(v, None);
                        }
                    }
                };
                if storage_twin.is_some() {
                    match unsafe { d.create_image_view(&sv_info, None) } {
                        Ok(v) => storage_view = v,
                        Err(e) => {
                            cleanup(d, &[]);
                            bail!("vkCreateImageView (render target, UNORM storage) failed: {e}");
                        }
                    }
                }
                match unsafe { d.create_image_view(&sv_info.view_type(vk::ImageViewType::TYPE_2D_ARRAY).subresource_range(all_layers_mip0(aspect)), None) } {
                    Ok(v) => array_view = v,
                    Err(e) => {
                        cleanup(d, &[storage_view]);
                        bail!("vkCreateImageView (render target, 2D array) failed: {e}");
                    }
                }
                if let Some(a64_fmt) = atomic64_twin {
                    let mut a64_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
                    let a64_info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(a64_fmt)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, ..color_range() })
                        .push_next(&mut a64_usage);
                    match unsafe { d.create_image_view(&a64_info, None) } {
                        Ok(v) => atomic64_view = v,
                        Err(e) => {
                            cleanup(d, &[storage_view, array_view]);
                            bail!("vkCreateImageView (render target, R64_UINT storage) failed: {e}");
                        }
                    }
                    match unsafe { d.create_image_view(&a64_info.view_type(vk::ImageViewType::TYPE_2D_ARRAY).subresource_range(all_layers_mip0(aspect)), None) } {
                        Ok(v) => atomic64_array_view = v,
                        Err(e) => {
                            cleanup(d, &[storage_view, array_view, atomic64_view]);
                            bail!("vkCreateImageView (render target, R64_UINT 2D array) failed: {e}");
                        }
                    }
                }
            }
            Ok(view)
        })();
        let view = match res {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    for v in slice_views.iter().chain([&srv_array_view, &srv_cube_view]) {
                        if *v != vk::ImageView::null() {
                            d.destroy_image_view(*v, None);
                        }
                    }
                    d.destroy_image(image, None);
                    if memory != vk::DeviceMemory::null() {
                        d.free_memory(memory, None);
                    }
                }
                return Err(e);
            }
        };
        let kind = if desc.is_depth { "depth" } else { "color" };
        vk.set_object_name(image, &format!("hamlet.target.{kind}[0x{:x} {}x{}]", desc.key, desc.width, desc.height));
        self.images.insert(
            desc.key,
            TargetImage {
                desc: *desc,
                image,
                view,
                sampled_view,
                storage,
                storage_view: if storage_view != vk::ImageView::null() { storage_view } else if storage { view } else { vk::ImageView::null() },
                array_view,
                atomic64_view,
                atomic64_array_view,
                storage_twin,
                memory,
                alloc_bytes,
                priority_low: false,
                format,
                extent,
                aspect,
                layout: vk::ImageLayout::UNDEFINED,
                depth_sampled,
                transfer_src,
                layers,
                mips,
                has_mesh: self.has_mesh,
                slice_views,
                srv_array_view,
                srv_cube_view,
                view_formats,
                alias_views: HashMap::new(),
                mip_storage_views: HashMap::new(),
                alias_slots: Vec::new(),
                storage_alias_slots: Vec::new(),
            },
        );
        self.fresh.push(desc.key);
        Ok(true)
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted `(2D, 2D-array)` alias view of
    /// colour target `key` in `dxgi_format` covering all mips.
    pub fn ensure_alias_view(
        &mut self,
        key: u64,
        dxgi_format: u32,
        srv_index: u32,
    ) -> Result<(vk::ImageView, vk::ImageView, vk::ImageLayout)> {
        self.ensure_alias_view_mip(key, dxgi_format, 0, 0, srv_index)
    }

    /// Create (or reuse) a `SAMPLED`-only format-reinterpreted and/or mip-subrange `(2D, 2D-array)`
    /// alias view of colour target `key` in `dxgi_format`, returning `(view_2d, view_2d_array, layout)`.
    /// Uses `VkImageViewUsageCreateInfo { usage: SAMPLED }` so packed formats like
    /// `E5B9G9R9_UFLOAT_PACK32` that lack `STORAGE` / `COLOR_ATTACHMENT` features validate cleanly.
    pub fn ensure_alias_view_mip(
        &mut self,
        key: u64,
        dxgi_format: u32,
        first_mip: u16,
        mip_count: u16,
        srv_index: u32,
    ) -> Result<(vk::ImageView, vk::ImageView, vk::ImageLayout)> {
        let t = self.images.get_mut(&key).with_context(|| format!("no target image for alias key 0x{key:x}"))?;
        let req_dxgi = if dxgi_format != 0 { dxgi_format } else { t.desc.dxgi_format };
        let (alias_fmt, view_aspect) = if t.is_depth() {
            if !t.depth_sampled {
                bail!("depth SRV mip alias not supported on unsampled depth target 0x{key:x}");
            }
            if req_dxgi != t.desc.dxgi_format {
                bail!("format-reinterpreted alias not supported on depth target 0x{key:x}");
            }
            (t.format, vk::ImageAspectFlags::DEPTH)
        } else {
            let fmt = vk_target_format(req_dxgi, false)
                .with_context(|| format!("unsupported alias DXGI format {req_dxgi} for target 0x{key:x}"))?;
            (fmt, vk::ImageAspectFlags::COLOR)
        };
        let base_mip = (first_mip as u32).min(t.mips.saturating_sub(1));
        let count = if mip_count == 0 || mip_count == u16::MAX {
            t.mips.saturating_sub(base_mip).max(1)
        } else {
            (mip_count as u32).min(t.mips.saturating_sub(base_mip)).max(1)
        };
        let layout = t.srv_layout();
        if alias_fmt == t.format && base_mip == 0 && count == t.mips {
            if srv_index != 0 && !t.alias_slots.contains(&srv_index) {
                t.alias_slots.push(srv_index);
            }
            return Ok((t.srv_view(), t.srv_array_view, layout));
        }
        if alias_fmt != t.format && !t.view_formats.contains(&alias_fmt) {
            bail!(
                "alias format {alias_fmt:?} (DXGI {req_dxgi}) is not in target 0x{key:x} format list {:?}",
                t.view_formats
            );
        }
        let cache_key = TargetAliasKey::FormatMip { dxgi_format: req_dxgi, first_mip: base_mip as u16, mip_count: count as u16 };
        if let Some(&(v2d, v2da)) = t.alias_views.get(&cache_key) {
            if srv_index != 0 && !t.alias_slots.contains(&srv_index) {
                t.alias_slots.push(srv_index);
            }
            return Ok((v2d, v2da, layout));
        }
        let swizzle = if t.is_depth() {
            vk::ComponentMapping::default()
        } else if alias_fmt == t.format {
            sampled_swizzle(req_dxgi, alias_fmt).unwrap_or_default()
        } else {
            crate::textures::texel_swizzle(req_dxgi)
        };
        let range_2d = vk::ImageSubresourceRange {
            aspect_mask: view_aspect,
            base_mip_level: base_mip,
            level_count: count,
            base_array_layer: 0,
            layer_count: 1,
        };
        let range_arr = vk::ImageSubresourceRange { layer_count: t.layers, ..range_2d };
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info_2d = vk::ImageViewCreateInfo::default()
            .image(t.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(alias_fmt)
            .components(swizzle)
            .subresource_range(range_2d)
            .push_next(&mut usage_ci);
        let v2d = unsafe { self.device.create_image_view(&info_2d, None) }
            .with_context(|| format!("vkCreateImageView (target 0x{key:x} 2D alias {alias_fmt:?} mip {base_mip}+{count})"))?;
        let info_arr = info_2d.view_type(vk::ImageViewType::TYPE_2D_ARRAY).subresource_range(range_arr);
        let v2da = match unsafe { self.device.create_image_view(&info_arr, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { self.device.destroy_image_view(v2d, None) };
                return Err(e).with_context(|| format!("vkCreateImageView (target 0x{key:x} 2D-array alias {alias_fmt:?} mip {base_mip}+{count})"));
            }
        };
        t.alias_views.insert(cache_key, (v2d, v2da));
        if srv_index != 0 && !t.alias_slots.contains(&srv_index) {
            t.alias_slots.push(srv_index);
        }
        Ok((v2d, v2da, layout))
    }

    /// Create (or reuse) a `SAMPLED`-only stencil-aspect `(2D, 2D-array)` view of depth-stencil
    /// target `key`, swizzled `(ZERO, R, ZERO, ONE)` so `.g` (`dmask: 2`) reads the stencil `uint8`
    /// matching DXGI `X32_TYPELESS_G8X24_UINT` / `X24_TYPELESS_G8_UINT` / `X16_TYPELESS_G8_UINT`.
    pub fn ensure_stencil_view(
        &mut self,
        key: u64,
        srv_index: u32,
    ) -> Result<(vk::ImageView, vk::ImageView, vk::ImageLayout)> {
        let t = self.images.get_mut(&key).with_context(|| format!("no target image for stencil key 0x{key:x}"))?;
        if !t.is_depth() || !t.depth_sampled || !t.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            bail!(
                "stencil SRV not supported on target 0x{key:x} (depth={} sampled={} aspect={:?})",
                t.is_depth(),
                t.depth_sampled,
                t.aspect
            );
        }
        let layout = t.srv_layout();
        if let Some(&(v2d, v2da)) = t.alias_views.get(&TargetAliasKey::Stencil) {
            if srv_index != 0 && !t.alias_slots.contains(&srv_index) {
                t.alias_slots.push(srv_index);
            }
            return Ok((v2d, v2da, layout));
        }
        let swizzle = vk::ComponentMapping {
            r: vk::ComponentSwizzle::ZERO,
            g: vk::ComponentSwizzle::R,
            b: vk::ComponentSwizzle::ZERO,
            a: vk::ComponentSwizzle::ONE,
        };
        let range_2d = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::STENCIL,
            base_mip_level: 0,
            level_count: t.mips,
            base_array_layer: 0,
            layer_count: 1,
        };
        let range_arr = vk::ImageSubresourceRange { layer_count: t.layers, ..range_2d };
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info_2d = vk::ImageViewCreateInfo::default()
            .image(t.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(t.format)
            .components(swizzle)
            .subresource_range(range_2d)
            .push_next(&mut usage_ci);
        let v2d = unsafe { self.device.create_image_view(&info_2d, None) }
            .with_context(|| format!("vkCreateImageView (target 0x{key:x} stencil 2D)"))?;
        let info_arr = info_2d.view_type(vk::ImageViewType::TYPE_2D_ARRAY).subresource_range(range_arr);
        let v2da = match unsafe { self.device.create_image_view(&info_arr, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { self.device.destroy_image_view(v2d, None) };
                return Err(e).with_context(|| format!("vkCreateImageView (target 0x{key:x} stencil 2D-array)"));
            }
        };
        t.alias_views.insert(TargetAliasKey::Stencil, (v2d, v2da));
        if srv_index != 0 && !t.alias_slots.contains(&srv_index) {
            t.alias_slots.push(srv_index);
        }
        Ok((v2d, v2da, layout))
    }

    /// Create (or reuse) per-mip `(SAMPLED, STORAGE, optional R64_UINT)` views at `base_mip_level = mip`
    /// (`level_count = 1`) for a multi-mip colour UAV target.
    pub fn ensure_mip_storage_view(
        &mut self,
        key: u64,
        mip: u16,
        slot: u32,
    ) -> Result<(MipStorageViews, vk::ImageLayout)> {
        let t = self.images.get_mut(&key).with_context(|| format!("no target image for mip UAV key 0x{key:x}"))?;
        if t.is_depth() || !t.storage {
            bail!("mip UAV not supported on target 0x{key:x} (depth={} storage={})", t.is_depth(), t.storage);
        }
        let m = (mip as u32).min(t.mips.saturating_sub(1)) as u16;
        let layout = t.srv_layout();
        if m == 0 {
            if slot != 0 && !t.storage_alias_slots.contains(&slot) {
                t.storage_alias_slots.push(slot);
            }
            return Ok((
                MipStorageViews {
                    srv_2d: t.srv_view(),
                    srv_2da: t.srv_array_view,
                    storage_2d: t.storage_view,
                    storage_2da: t.array_view,
                    atomic64_2d: t.atomic64_view,
                    atomic64_2da: t.atomic64_array_view,
                },
                layout,
            ));
        }
        if let Some(&v) = t.mip_storage_views.get(&m) {
            if slot != 0 && !t.storage_alias_slots.contains(&slot) {
                t.storage_alias_slots.push(slot);
            }
            return Ok((v, layout));
        }
        let range_2d = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: m as u32,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let range_arr = vk::ImageSubresourceRange { layer_count: t.layers, ..range_2d };
        let storage_fmt = t.storage_twin.unwrap_or(t.format);
        let swizzle = sampled_swizzle(t.desc.dxgi_format, t.format);
        let mut created: Vec<vk::ImageView> = Vec::new();
        let make = |d: &ash::Device,
                    created: &mut Vec<vk::ImageView>,
                    vtype: vk::ImageViewType,
                    fmt: vk::Format,
                    range: vk::ImageSubresourceRange,
                    usage: vk::ImageUsageFlags,
                    comp: Option<vk::ComponentMapping>|
         -> Result<vk::ImageView> {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let mut ci = vk::ImageViewCreateInfo::default()
                .image(t.image)
                .view_type(vtype)
                .format(fmt)
                .subresource_range(range)
                .push_next(&mut u);
            if let Some(c) = comp {
                ci = ci.components(c);
            }
            let v = unsafe { d.create_image_view(&ci, None) }?;
            created.push(v);
            Ok(v)
        };
        let built = (|| -> Result<MipStorageViews> {
            let (srv_2d, srv_2da, storage_2d, storage_2da) = if t.storage_twin.is_none() && swizzle.is_none() {
                let both = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
                let v2d = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D, t.format, range_2d, both, None)?;
                let v2da = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D_ARRAY, t.format, range_arr, both, None)?;
                (v2d, v2da, v2d, v2da)
            } else {
                let s2d = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D, t.format, range_2d, vk::ImageUsageFlags::SAMPLED, swizzle)?;
                let s2da = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D_ARRAY, t.format, range_arr, vk::ImageUsageFlags::SAMPLED, swizzle)?;
                let u2d = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D, storage_fmt, range_2d, vk::ImageUsageFlags::STORAGE, None)?;
                let u2da = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D_ARRAY, storage_fmt, range_arr, vk::ImageUsageFlags::STORAGE, None)?;
                (s2d, s2da, u2d, u2da)
            };
            let (atomic64_2d, atomic64_2da) = if t.atomic64_view != vk::ImageView::null() {
                let a2d = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D, vk::Format::R64_UINT, range_2d, vk::ImageUsageFlags::STORAGE, None)?;
                let a2da = make(&self.device, &mut created, vk::ImageViewType::TYPE_2D_ARRAY, vk::Format::R64_UINT, range_arr, vk::ImageUsageFlags::STORAGE, None)?;
                (a2d, a2da)
            } else {
                (vk::ImageView::null(), vk::ImageView::null())
            };
            Ok(MipStorageViews { srv_2d, srv_2da, storage_2d, storage_2da, atomic64_2d, atomic64_2da })
        })();
        let views = match built {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    for v in created {
                        self.device.destroy_image_view(v, None);
                    }
                }
                return Err(e).with_context(|| format!("vkCreateImageView (target 0x{key:x} mip {m} UAV)"));
            }
        };
        t.mip_storage_views.insert(m, views);
        if slot != 0 && !t.storage_alias_slots.contains(&slot) {
            t.storage_alias_slots.push(slot);
        }
        Ok((views, layout))
    }

    /// Record the first-use initialisation of every image created since the last call:
    /// cleared to zero (depth 1.0) and moved to its resting layout in two batched narrow barriers.
    pub fn init_fresh(&mut self, cmd: vk::CommandBuffer) {
        let keys = std::mem::take(&mut self.fresh);
        if keys.is_empty() {
            return;
        }
        let mut to_dst = Vec::with_capacity(keys.len());
        let mut valid_keys = Vec::with_capacity(keys.len());
        for k in keys {
            let Some(t) = self.images.get_mut(&k) else { continue };
            if let Some(b) = t.transition_barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL) {
                to_dst.push(b);
            }
            valid_keys.push(k);
        }
        if !to_dst.is_empty() {
            unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst)) };
        }
        for &k in &valid_keys {
            let Some(t) = self.images.get(&k) else { continue };
            unsafe {
                if t.is_depth() {
                    let v = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
                    self.device.cmd_clear_depth_stencil_image(cmd, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &[t.range()]);
                } else {
                    let v = clear_color_value(t.format, [0; 4]);
                    self.device.cmd_clear_color_image(cmd, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &[t.range()]);
                }
            }
        }
        let mut to_rest = Vec::with_capacity(valid_keys.len());
        for k in valid_keys {
            let Some(t) = self.images.get_mut(&k) else { continue };
            let rest = t.resting_layout();
            if let Some(b) = t.transition_barrier(rest) {
                to_rest.push(b);
            }
        }
        if !to_rest.is_empty() {
            unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_rest)) };
        }
    }

    /// Return every image to its resting layout (end of a frame's recording).
    pub fn rest_all(&mut self, cmd: vk::CommandBuffer) {
        let keys: Vec<u64> = self.images.iter().filter(|(_, t)| t.layout != vk::ImageLayout::UNDEFINED).map(|(k, _)| *k).collect();
        self.transition_many(cmd, &keys, None);
    }

    /// Move every image in `keys` to `to` (`None` = each one's resting layout) with a single
    /// narrow `vkCmdPipelineBarrier2`; images already there are skipped. Returns the transitions.
    pub fn transition_many(&mut self, cmd: vk::CommandBuffer, keys: &[u64], to: Option<vk::ImageLayout>) -> u64 {
        let mut barriers = Vec::new();
        for k in keys {
            let Some(t) = self.images.get_mut(k) else { continue };
            let target = to.unwrap_or_else(|| t.resting_layout());
            if let Some(b) = t.transition_barrier(target) {
                barriers.push(b);
            }
        }
        if !barriers.is_empty() {
            unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
        }
        barriers.len() as u64
    }

    /// Record a clear of array slice `slice` of colour target `key` (outside a render pass).
    /// `rgba_bits` carries the raw 32-bit lane bit patterns, interpreted as `uint32` / `int32`
    /// for integer formats and `float32` for float/normalized formats.
    /// When `rects` is non-empty and partial, clears only those rectangles via dynamic rendering
    /// + `vkCmdClearAttachments` and returns `true`.
    pub fn clear_color(&mut self, cmd: vk::CommandBuffer, key: u64, slice: u16, rgba_bits: [u32; 4], rects: &[[i32; 4]]) -> bool {
        let Some(t) = self.images.get_mut(&key) else { return false };
        if t.is_depth() {
            return false;
        }
        let v = clear_color_value(t.format, rgba_bits);
        if !rects.is_empty() {
            let vk_rects = clamp_clear_rects(rects, t.extent);
            if vk_rects.is_empty() {
                return false;
            }
            if !is_full_clear_rect(&vk_rects, t.extent) {
                t.prepare_attachment_write(&self.device, cmd, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                let color_att = [vk::RenderingAttachmentInfo::default()
                    .image_view(t.slice_view(slice))
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let rendering = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: t.extent })
                    .layer_count(1)
                    .color_attachments(&color_att);
                let clear_att = [vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue { color: v },
                }];
                unsafe {
                    self.device.cmd_begin_rendering(cmd, &rendering);
                    self.device.cmd_clear_attachments(cmd, &clear_att, &vk_rects);
                    self.device.cmd_end_rendering(cmd);
                }
                let rest = t.resting_layout();
                t.transition(&self.device, cmd, rest);
                return true;
            }
        }
        t.prepare_transfer_write(&self.device, cmd);
        let range = vk::ImageSubresourceRange { base_array_layer: (slice as u32).min(t.layers - 1), layer_count: 1, ..t.range() };
        unsafe { self.device.cmd_clear_color_image(cmd, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &[range]) };
        // Back to rest, so a shader sampling it before the next pass sees the layout its
        // descriptor names (prep H §2.2 step 4).
        let rest = t.resting_layout();
        t.transition(&self.device, cmd, rest);
        false
    }

    /// Record a clear of array slice `slice` of depth target `key` (`flags`: bit 0 depth,
    /// bit 1 stencil). When `rects` is non-empty and partial, clears only those rectangles via
    /// dynamic rendering + `vkCmdClearAttachments` and returns `true`.
    pub fn clear_depth(&mut self, cmd: vk::CommandBuffer, key: u64, slice: u16, flags: u32, depth: f32, stencil: u8, rects: &[[i32; 4]]) -> bool {
        let Some(t) = self.images.get_mut(&key) else { return false };
        if !t.is_depth() {
            return false;
        }
        let mut aspect = vk::ImageAspectFlags::empty();
        if flags & 1 != 0 {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if flags & 2 != 0 && t.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        if aspect.is_empty() {
            return false;
        }
        let v = vk::ClearDepthStencilValue { depth: if depth.is_finite() { depth.clamp(0.0, 1.0) } else { 1.0 }, stencil: stencil as u32 };
        if !rects.is_empty() {
            let vk_rects = clamp_clear_rects(rects, t.extent);
            if vk_rects.is_empty() {
                return false;
            }
            if !is_full_clear_rect(&vk_rects, t.extent) {
                t.prepare_attachment_write(&self.device, cmd, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                let ds_att = vk::RenderingAttachmentInfo::default()
                    .image_view(t.slice_view(slice))
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let mut rendering = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: t.extent })
                    .layer_count(1)
                    .depth_attachment(&ds_att);
                if t.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    rendering = rendering.stencil_attachment(&ds_att);
                }
                let clear_att = [vk::ClearAttachment {
                    aspect_mask: aspect,
                    color_attachment: 0,
                    clear_value: vk::ClearValue { depth_stencil: v },
                }];
                unsafe {
                    self.device.cmd_begin_rendering(cmd, &rendering);
                    self.device.cmd_clear_attachments(cmd, &clear_att, &vk_rects);
                    self.device.cmd_end_rendering(cmd);
                }
                let rest = t.resting_layout();
                t.transition(&self.device, cmd, rest);
                return true;
            }
        }
        t.prepare_transfer_write(&self.device, cmd);
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_array_layer: (slice as u32).min(t.layers - 1), ..color_range() };
        unsafe { self.device.cmd_clear_depth_stencil_image(cmd, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &[range]) };
        let rest = t.resting_layout();
        t.transition(&self.device, cmd, rest);
        false
    }
}

impl Drop for RenderTargetPool {
    fn drop(&mut self) {
        ACTIVE_TARGET_POOLS.fetch_sub(1, Ordering::Relaxed);
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, t) in self.images.drain() {
                destroy_target(&self.device, &t);
            }
            for (_, t) in self.retired.drain(..) {
                destroy_target(&self.device, &t);
            }
            for def in [self.black_default.take(), self.white_default.take()].into_iter().flatten() {
                self.device.destroy_image_view(def.view_cube, None);
                self.device.destroy_image_view(def.view_2d_array, None);
                self.device.destroy_image_view(def.view_2d, None);
                self.device.destroy_image(def.image, None);
                self.device.free_memory(def.memory, None);
            }
        }
    }
}

/// # Safety
/// The GPU must be done with `t`.
unsafe fn destroy_target(d: &ash::Device, t: &TargetImage) {
    unsafe {
        for &(v2d, v2da) in t.alias_views.values() {
            if v2d != vk::ImageView::null() {
                d.destroy_image_view(v2d, None);
            }
            if v2da != vk::ImageView::null() {
                d.destroy_image_view(v2da, None);
            }
        }
        for mv in t.mip_storage_views.values() {
            if mv.srv_2d != vk::ImageView::null() {
                d.destroy_image_view(mv.srv_2d, None);
            }
            if mv.srv_2da != vk::ImageView::null() {
                d.destroy_image_view(mv.srv_2da, None);
            }
            if mv.storage_2d != vk::ImageView::null() && mv.storage_2d != mv.srv_2d {
                d.destroy_image_view(mv.storage_2d, None);
            }
            if mv.storage_2da != vk::ImageView::null() && mv.storage_2da != mv.srv_2da {
                d.destroy_image_view(mv.storage_2da, None);
            }
            if mv.atomic64_2d != vk::ImageView::null() {
                d.destroy_image_view(mv.atomic64_2d, None);
            }
            if mv.atomic64_2da != vk::ImageView::null() {
                d.destroy_image_view(mv.atomic64_2da, None);
            }
        }
        for &v in t.slice_views.iter().chain([&t.srv_array_view, &t.srv_cube_view]) {
            if v != vk::ImageView::null() {
                d.destroy_image_view(v, None);
            }
        }
        if t.sampled_view != vk::ImageView::null() {
            d.destroy_image_view(t.sampled_view, None);
        }
        if t.array_view != vk::ImageView::null() {
            d.destroy_image_view(t.array_view, None);
        }
        if t.atomic64_view != vk::ImageView::null() {
            d.destroy_image_view(t.atomic64_view, None);
        }
        if t.atomic64_array_view != vk::ImageView::null() {
            d.destroy_image_view(t.atomic64_array_view, None);
        }
        if t.storage_view != vk::ImageView::null() && t.storage_view != t.view {
            d.destroy_image_view(t.storage_view, None);
        }
        d.destroy_image_view(t.view, None);
        d.destroy_image(t.image, None);
        d.free_memory(t.memory, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volumes::{VolumeDesc, VolumePool};
    use crate::{BindlessResources, VkConfig};

    #[test]
    fn clear_color_kind_and_alias_family_preserve_dcc_on_standard_targets() {
        assert_eq!(color_format_kind(vk::Format::R32_UINT), ColorFormatKind::Uint);
        assert_eq!(color_format_kind(vk::Format::R32_SINT), ColorFormatKind::Sint);
        assert_eq!(color_format_kind(vk::Format::R16G16B16A16_SFLOAT), ColorFormatKind::Float);
        assert_eq!(color_format_kind(vk::Format::R8G8B8A8_UNORM), ColorFormatKind::Float);

        // Bit-cast 0xFFFFFFFF sentinel is preserved verbatim in uint32/int32 lanes.
        let u = clear_color_value(vk::Format::R32_UINT, [0xFFFF_FFFF; 4]);
        assert_eq!(unsafe { u.uint32 }, [0xFFFF_FFFF; 4]);
        let s = clear_color_value(vk::Format::R32_SINT, [0xFFFF_FFFF; 4]);
        assert_eq!(unsafe { s.int32 }, [-1; 4]);
        let f = clear_color_value(vk::Format::R32_SFLOAT, [1.5f32.to_bits(), 0, 0, 1.0f32.to_bits()]);
        assert_eq!(unsafe { f.float32 }, [1.5, 0.0, 0.0, 1.0]);

        // 32-bit UAV alias family covers R32_UINT -> E5B9G9R9 / R32_SFLOAT / B10G11R11.
        assert!(sampled_alias_compatible(vk::Format::R32_UINT, vk::Format::E5B9G9R9_UFLOAT_PACK32));
        assert!(sampled_alias_compatible(vk::Format::R32_UINT, vk::Format::R32_SFLOAT));
        assert!(sampled_alias_compatible(vk::Format::R32_UINT, vk::Format::B10G11R11_UFLOAT_PACK32));
        // Standard un-aliased render targets stay non-mutable to preserve hardware DCC.
        assert!(sampled_alias_family(vk::Format::R8G8B8A8_UNORM).is_empty());
        assert!(sampled_alias_family(vk::Format::B8G8R8A8_UNORM).is_empty());
        assert!(sampled_alias_family(vk::Format::R16G16B16A16_SFLOAT).is_empty());
    }

    /// Live RX 7800 XT, VVL + Sync Validation ON:
    /// 1) 2D `R32_UINT` target + 3D `80x45x64` `R32_UINT` volume create `SAMPLED`-only
    ///    `E5B9G9R9_UFLOAT_PACK32` / `R32_SFLOAT` alias views (`VkImageViewUsageCreateInfo`) and
    ///    bind cleanly into bindless slots with 0 VVL errors/warnings;
    /// 2) Standard `RGBA8`/`RGBA16F` targets stay non-mutable (`view_formats.len() == 1`);
    /// 3) `clear_color` with `[0xFFFFFFFF; 4]` on `R32_UINT` writes exact `0xFFFFFFFF` on GPU.
    #[test]
    fn vulkan_live_r32_uint_sampled_alias_and_sentinel_clear() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-M6P3M3-Targets".into(), ..Default::default() })
            .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = BindlessResources::new(&vk).expect("bindless sets");
            let mut targets = RenderTargetPool::new(&vk);
            let mut volumes = VolumePool::new(&vk);

            let r32u = RenderTargetDesc {
                key: 0x2000,
                width: 64,
                height: 64,
                dxgi_format: 42, // R32_UINT
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            assert!(targets.ensure(&vk, &r32u).expect("R32_UINT 2D target"));
            let t = targets.get(r32u.key).unwrap();
            assert!(t.view_formats.contains(&vk::Format::E5B9G9R9_UFLOAT_PACK32));
            assert!(t.view_formats.contains(&vk::Format::R32_SFLOAT));
            assert!(t.view_formats.contains(&vk::Format::B10G11R11_UFLOAT_PACK32));

            let slot_e5 = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 100;
            let (v2d, v2da, layout) = targets.ensure_alias_view(r32u.key, 67, slot_e5).expect("E5B9G9R9 2D alias");
            bindless.write_frontend_texture_2d(slot_e5, v2d, layout).expect("bind 2D alias");
            bindless.write_frontend_texture_2d_array(slot_e5, v2da, layout).expect("bind 2D-array alias");

            let slot_f32 = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 101;
            let (vf, vfa, lf) = targets.ensure_alias_view(r32u.key, 41, slot_f32).expect("R32_SFLOAT 2D alias");
            bindless.write_frontend_texture_2d(slot_f32, vf, lf).expect("bind R32F alias");
            bindless.write_frontend_texture_2d_array(slot_f32, vfa, lf).expect("bind R32F array alias");

            // Standard un-aliased targets stay non-mutable (preserve hardware DCC).
            let rgba8 = RenderTargetDesc { key: 0x2001, dxgi_format: 28, srv_index: 0, ..r32u };
            let rgba16f = RenderTargetDesc { key: 0x2002, dxgi_format: 10, srv_index: 0, ..r32u };
            targets.ensure(&vk, &rgba8).expect("RGBA8 target");
            targets.ensure(&vk, &rgba16f).expect("RGBA16F target");
            assert_eq!(targets.get(rgba8.key).unwrap().view_formats.len(), 1);
            assert_eq!(targets.get(rgba16f.key).unwrap().view_formats.len(), 1);

            // 3D 80x45x64 R32_UINT volume -> E5B9G9R9_UFLOAT_PACK32 SAMPLED-only 3D alias.
            let vol = VolumeDesc {
                key: 0x3000,
                width: 80,
                height: 45,
                depth: 64,
                dxgi_format: 42,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 1,
                storage_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 1,
            };
            let vbase = volumes.ensure(&vk, &vol).expect("R32_UINT 3D volume").expect("new volume");
            bindless.write_volume(vol.srv_index, vol.storage_index, vbase).expect("bind base volume");
            let slot_v_e5 = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 102;
            let (v3d_alias, _, is_1d) = volumes.ensure_alias_view(vol.key, 67, slot_v_e5).expect("E5B9G9R9 3D alias");
            assert!(!is_1d);
            bindless.write_volume(slot_v_e5, 0, v3d_alias).expect("bind 3D alias");

            // Clear the 2D R32_UINT target with 0xFFFFFFFF and read back pixel (0, 0) on GPU.
            let d = &vk.device;
            unsafe {
                let buf = d
                    .create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(4)
                            .usage(vk::BufferUsageFlags::TRANSFER_DST)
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
                let mem = d
                    .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty), None)
                    .unwrap();
                d.bind_buffer_memory(buf, mem, 0).unwrap();

                let cp = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                        None,
                    )
                    .unwrap();
                let cmd = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                targets.init_fresh(cmd);
                volumes.init_fresh(cmd);
                targets.clear_color(cmd, r32u.key, 0, [0xFFFF_FFFF; 4], &[]);
                let img = targets.get_mut(r32u.key).unwrap();
                img.transition(d, cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
                d.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                let rest = img.resting_layout();
                img.transition(d, cmd, rest);
                d.end_command_buffer(cmd).unwrap();

                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                {
                    let q = vk.graphics_queue.lock().unwrap();
                    d.queue_submit2(*q, &submit, vk::Fence::null()).unwrap();
                }
                d.device_wait_idle().unwrap();

                let ptr = d.map_memory(mem, 0, 4, vk::MemoryMapFlags::empty()).unwrap() as *const u32;
                let got = *ptr;
                d.unmap_memory(mem);
                assert_eq!(got, 0xFFFF_FFFF, "R32_UINT clear must preserve 0xFFFFFFFF sentinel");

                d.destroy_command_pool(cp, None);
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }

            volumes.destroy_all();
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    /// Live RX 7800 XT, VVL + Sync Validation ON (m6 p3m6):
    /// 1) Depth-stencil targets (`D32_SFLOAT_S8_UINT` and `D16_UNORM_S8_UINT`) create `SAMPLED`-only
    ///    stencil views (`VK_IMAGE_ASPECT_STENCIL_BIT`, swizzled `ZERO/R/ZERO/ONE`) and bind cleanly
    ///    into bindless set 1 with 0 VVL errors/warnings;
    /// 2) Multi-mip colour UAV target (`64x64`, `mips=4`, `R16G16_SFLOAT`) creates ONE real 4-mip
    ///    `VkImage`, per-mip UAV views (`mip 1..3`), full-chain SRV view, and mip-subrange SRV alias
    ///    (`first_mip=1, mip_count=2`), transitions/clears all 4 mips cleanly with 0 VVL messages.
    #[test]
    fn vulkan_live_stencil_srv_and_multimip_uav() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-M6P3M6-StencilMip".into(), ..Default::default() })
            .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = BindlessResources::new(&vk).expect("bindless sets");
            let mut targets = RenderTargetPool::new(&vk);

            // 1. D32_SFLOAT_S8_UINT and D16_UNORM_S8_UINT stencil SRV views.
            for (idx, (key, dxgi)) in [(0x4000u64, 19u32), (0x4001u64, 118u32)].into_iter().enumerate() {
                let d_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 20 + idx as u32 * 2;
                let s_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 21 + idx as u32 * 2;
                let ds = RenderTargetDesc {
                    key,
                    width: 64,
                    height: 64,
                    dxgi_format: dxgi,
                    srv_index: d_slot,
                    is_depth: true,
                    array_size: 1,
                    slice: 0,
                    mips: 1,
                };
                assert!(targets.ensure(&vk, &ds).expect("depth-stencil target"));
                let t = targets.get(key).unwrap();
                assert!(t.depth_sampled);
                assert!(t.aspect.contains(vk::ImageAspectFlags::STENCIL));
                bindless.write_frontend_texture_2d(d_slot, t.srv_view(), t.srv_layout()).expect("bind depth SRV");
                let (sv2d, sv2da, slayout) = targets.ensure_stencil_view(key, s_slot).expect("stencil SRV view");
                assert_ne!(sv2d, vk::ImageView::null());
                assert_ne!(sv2da, vk::ImageView::null());
                bindless.write_frontend_texture_2d(s_slot, sv2d, slayout).expect("bind stencil 2D SRV");
                bindless.write_frontend_texture_2d_array(s_slot, sv2da, slayout).expect("bind stencil 2D-array SRV");
            }

            // 2. Single 4-mip R16G16_SFLOAT UAV target + per-mip UAV views + mip-subrange SRV alias.
            let mip_desc = RenderTargetDesc {
                key: 0x4100,
                width: 64,
                height: 64,
                dxgi_format: 34, // R16G16_FLOAT
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 30,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            assert!(targets.ensure(&vk, &mip_desc).expect("4-mip UAV target"));
            {
                let t = targets.get(mip_desc.key).unwrap();
                assert_eq!(t.mips, 4);
                assert!(t.storage);
                assert_ne!(t.sampled_view, vk::ImageView::null(), "multi-mip target has dedicated full-chain sampled view");
                bindless.write_frontend_texture_2d(mip_desc.srv_index, t.srv_view(), t.srv_layout()).expect("bind full-chain SRV");
                bindless.write_storage_image(mip_desc.srv_index, t.storage_view, t.array_view).expect("bind mip 0 UAV");
            }
            for mip in 1..4u16 {
                let uav_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 30 + mip as u32;
                let (mv, layout) = targets.ensure_mip_storage_view(mip_desc.key, mip, uav_slot).expect("per-mip UAV view");
                bindless.write_frontend_texture_2d(uav_slot, mv.srv_2d, layout).expect("bind mip SRV");
                bindless.write_storage_image(uav_slot, mv.storage_2d, mv.storage_2da).expect("bind mip UAV");
            }
            let sub_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 120;
            let (sv2d, sv2da, layout) = targets.ensure_alias_view_mip(mip_desc.key, 34, 1, 2, sub_slot).expect("mip subrange SRV");
            bindless.write_frontend_texture_2d(sub_slot, sv2d, layout).expect("bind mip subrange 2D");
            bindless.write_frontend_texture_2d_array(sub_slot, sv2da, layout).expect("bind mip subrange 2D-array");

            // Submit init_fresh + clear_depth (stencil=5) + clear_color (all 4 mips) + rest_all.
            let d = &vk.device;
            unsafe {
                let cp = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                        None,
                    )
                    .unwrap();
                let cmd = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                targets.init_fresh(cmd);
                targets.clear_depth(cmd, 0x4000, 0, 3, 0.25, 5, &[]);
                targets.clear_depth(cmd, 0x4001, 0, 3, 0.5, 7, &[]);
                targets.clear_color(cmd, mip_desc.key, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0], &[]);
                targets.rest_all(cmd);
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
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    #[test]
    fn vulkan_live_multimip_depth_target_and_srv_views() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-MultiMipDepth".into(), ..Default::default() })
            .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let bindless = BindlessResources::new(&vk).expect("bindless sets");
            let mut targets = RenderTargetPool::new(&vk);
            let d_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 40;
            let s_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 41;
            let sub_slot = crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 42;
            let ds = RenderTargetDesc {
                key: 0x5100,
                width: 64,
                height: 64,
                dxgi_format: 19, // R32G8X24_TYPELESS / D32_SFLOAT_S8_UINT
                srv_index: d_slot,
                is_depth: true,
                array_size: 1,
                slice: 0,
                mips: 4,
            };
            assert!(targets.ensure(&vk, &ds).expect("4-mip depth target"));
            let t = targets.get(ds.key).unwrap();
            assert_eq!(t.mips, 4, "depth target must preserve multi-mip chain");
            assert!(t.depth_sampled);
            bindless.write_frontend_texture_2d(d_slot, t.srv_view(), t.srv_layout()).expect("depth full-chain SRV");
            let (sv2d, sv2da, slayout) = targets.ensure_stencil_view(ds.key, s_slot).expect("stencil SRV");
            bindless.write_frontend_texture_2d(s_slot, sv2d, slayout).expect("stencil 2D SRV");
            bindless.write_frontend_texture_2d_array(s_slot, sv2da, slayout).expect("stencil 2D-array SRV");
            let (mv2d, mv2da, mlayout) = targets.ensure_alias_view_mip(ds.key, 19, 1, 2, sub_slot).expect("depth mip-subrange SRV");
            bindless.write_frontend_texture_2d(sub_slot, mv2d, mlayout).expect("depth mip subrange 2D");
            bindless.write_frontend_texture_2d_array(sub_slot, mv2da, mlayout).expect("depth mip subrange 2D-array");
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    #[test]
    fn narrow_layout_sync_masks_avoid_all_commands_and_chain_symmetrically() {
        for has_mesh in [false, true] {
            for layout in [
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ] {
                let (stage, src_acc, dst_acc) = layout_sync_masks(layout, has_mesh);
                assert!(
                    !stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS),
                    "layout {layout:?} must not use ALL_COMMANDS stage"
                );
                if layout != vk::ImageLayout::UNDEFINED {
                    assert_ne!(stage, vk::PipelineStageFlags2::NONE);
                    assert_ne!(dst_acc, vk::AccessFlags2::NONE);
                } else {
                    assert_eq!(src_acc, vk::AccessFlags2::NONE);
                }
            }
        }
    }

    /// Live RX 7800 XT, VVL + Sync Validation ON: batched narrow `begin_rendering` enter/exit
    /// and lazy rest-layout reuse (Pass 1 writes `[C0, C1, D0]`, Pass 2 rebinds `[C1, D0]` with
    /// same-layout barriers while restoring `C0` to rest in one `vkCmdPipelineBarrier2`).
    #[test]
    fn vulkan_live_batched_narrow_pass_and_lazy_rest_barriers() {
        let vk = VkContext::new(&VkConfig { app_name: "Hamlet-P4B1-NarrowBarriers".into(), ..Default::default() })
            .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut targets = RenderTargetPool::new(&vk);
            let c0 = RenderTargetDesc {
                key: 0x6100,
                width: 64,
                height: 64,
                dxgi_format: 28, // R8G8B8A8_UNORM
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 50,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            let c1 = RenderTargetDesc { key: 0x6101, srv_index: c0.srv_index + 1, ..c0 };
            let d0 = RenderTargetDesc {
                key: 0x6102,
                dxgi_format: 19, // D32_SFLOAT_S8_UINT
                srv_index: c0.srv_index + 2,
                is_depth: true,
                ..c0
            };
            assert!(targets.ensure(&vk, &c0).unwrap());
            assert!(targets.ensure(&vk, &c1).unwrap());
            assert!(targets.ensure(&vk, &d0).unwrap());

            let d = &vk.device;
            unsafe {
                let cp = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute),
                        None,
                    )
                    .unwrap();
                let cmd = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                targets.init_fresh(cmd);

                // Pass 1 enter: 1 batched narrow barrier for [C0, C1, D0].
                let mut enter1 = Vec::new();
                enter1.extend(targets.get_mut(c0.key).unwrap().transition_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
                enter1.extend(targets.get_mut(c1.key).unwrap().transition_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
                enter1.extend(targets.get_mut(d0.key).unwrap().transition_barrier(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
                assert_eq!(enter1.len(), 3);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&enter1));

                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } };
                let p1_colors = [
                    vk::RenderingAttachmentInfo::default()
                        .image_view(targets.get(c0.key).unwrap().view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE),
                    vk::RenderingAttachmentInfo::default()
                        .image_view(targets.get(c1.key).unwrap().view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE),
                ];
                let p1_depth = vk::RenderingAttachmentInfo::default()
                    .image_view(targets.get(d0.key).unwrap().view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let ri1 = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&p1_colors)
                    .depth_attachment(&p1_depth)
                    .stencil_attachment(&p1_depth);
                d.cmd_begin_rendering(cmd, &ri1);
                d.cmd_end_rendering(cmd);

                // Pass 2 enter (lazy rest): C0 -> rest, C1 & D0 stay in attachment optimal with same-layout barriers.
                let mut enter2 = Vec::new();
                let c0_rest = targets.get(c0.key).unwrap().resting_layout();
                enter2.extend(targets.get_mut(c0.key).unwrap().transition_barrier(c0_rest));
                enter2.push(targets.get(c1.key).unwrap().same_layout_barrier());
                enter2.push(targets.get(d0.key).unwrap().same_layout_barrier());
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&enter2));

                let p2_colors = [vk::RenderingAttachmentInfo::default()
                    .image_view(targets.get(c1.key).unwrap().view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let p2_depth = vk::RenderingAttachmentInfo::default()
                    .image_view(targets.get(d0.key).unwrap().view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let ri2 = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&p2_colors)
                    .depth_attachment(&p2_depth)
                    .stencil_attachment(&p2_depth);
                d.cmd_begin_rendering(cmd, &ri2);
                d.cmd_end_rendering(cmd);

                targets.rest_all(cmd);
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
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    #[test]
    fn target_base_key_strips_standin_and_mip_tags() {
        let base = 0x0000_0159_C8C6_0180u64;
        assert_eq!(target_base_key(base), base);
        assert_eq!(target_base_key(base | crate::frame::DEPTH_STORAGE_TAG), base);
        assert_eq!(target_base_key(base | crate::frame::STENCIL_STORAGE_TAG), base);
        assert_eq!(target_base_key(crate::frame::mip_key(base, 5)), base);
        assert_eq!(
            target_base_key(crate::frame::mip_key(base | crate::frame::DEPTH_STORAGE_TAG, 3)),
            base
        );
    }

    #[test]
    fn vulkan_live_target_epoch_retirement_and_black_default() {
        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-Targets-Retire".into(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut targets = RenderTargetPool::new(&vk);
            let (v2d, v2da, vcube) = targets.ensure_black_default(&vk).expect("black default");
            assert_ne!(v2d, vk::ImageView::null());
            assert_ne!(v2da, vk::ImageView::null());
            assert_ne!(vcube, vk::ImageView::null());
            // Idempotent second call returns identical handles.
            assert_eq!(targets.ensure_black_default(&vk).unwrap(), (v2d, v2da, vcube));

            let base = 0x42_0000u64;
            let depth = RenderTargetDesc {
                key: base,
                width: 64,
                height: 64,
                dxgi_format: 19,
                srv_index: crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 70,
                is_depth: true,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            let standin = RenderTargetDesc {
                key: base | crate::frame::DEPTH_STORAGE_TAG,
                width: 64,
                height: 64,
                dxgi_format: 41,
                srv_index: 0,
                is_depth: false,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            assert!(targets.ensure(&vk, &depth).unwrap());
            assert!(targets.ensure(&vk, &standin).unwrap());
            assert_eq!(targets.len(), 2);

            // Simulate frame 0 submitted (epoch 1), then resource released before frame 1.
            targets.note_submitted(0);
            let retired = targets.retire_by_base_key(base);
            assert_eq!(retired.len(), 2, "both base depth and DEPTH_STORAGE_TAG stand-in retire together");
            assert_eq!(targets.len(), 0);
            assert_eq!(targets.retired_len(), 2, "retired images stay alive until epoch completes");

            // Frame 0 finishes (completed_epoch=1 < retire_after=2) -> still retained.
            targets.retire_slot(0);
            assert_eq!(targets.retired_len(), 2);

            // Frame 1 submitted (epoch 2) and finishes -> retired targets are destroyed and freed.
            targets.note_submitted(1);
            targets.retire_slot(1);
            assert_eq!(targets.retired_len(), 0);
            assert_eq!(targets.retired_freed, 2);
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }

    #[test]
    fn vulkan_live_idle_redeferrable_priority_demotion_and_vram_breakdown() {
        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-Targets-IdleVram".into(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut targets = RenderTargetPool::new(&vk);
            assert_eq!(targets.vram_bytes(), 0);

            let mk = |key: u64, dxgi_format: u32, srv_index: u32, is_depth: bool| RenderTargetDesc {
                key,
                width: 128,
                height: 128,
                dxgi_format,
                srv_index,
                is_depth,
                array_size: 1,
                slice: 0,
                mips: 1,
            };
            // 1. Pure depth attachment (srv_index == 0, !storage, no aliases) -> SAFE to re-defer.
            let pure_depth = mk(0x7001, 19, 0, true);
            // 2. SRV-bearing depth target -> MUST be excluded from idle_redeferrable_keys.
            let srv_depth = mk(0x7002, 19, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 80, true);
            // 3. Compute-storage colour target (RGBA8 has STORAGE_IMAGE) -> MUST be excluded.
            let storage_color = mk(0x7003, 28, 0, false);
            // 4. Depth UAV stand-in -> SAFE to re-defer even with storage == true.
            let standin = mk(0x7004 | crate::frame::DEPTH_STORAGE_TAG, 41, 0, false);
            // 5. Active pure depth attachment (epoch 10 >= cutoff 5) -> MUST be excluded.
            let active_depth = mk(0x7005, 19, 0, true);
            // 6. Never-marked pure depth attachment (last_used_epoch == 0) -> MUST be excluded.
            let unmarked_depth = mk(0x7006, 19, 0, true);
            // 7. Pure depth with a stencil alias slot -> MUST be excluded.
            let aliased_depth = mk(0x7007, 19, 0, true);

            for d in [pure_depth, srv_depth, storage_color, standin, active_depth, unmarked_depth, aliased_depth] {
                assert!(targets.ensure(&vk, &d).unwrap());
            }
            assert!(targets.get(storage_color.key).unwrap().storage);
            assert!(!targets.get(pure_depth.key).unwrap().storage);
            let _ = targets
                .ensure_stencil_view(aliased_depth.key, crate::textures::FRONTEND_TEXTURE_INDEX_BASE + 81)
                .unwrap();

            for k in [pure_depth.key, srv_depth.key, storage_color.key, standin.key, aliased_depth.key] {
                targets.mark_used(k, 1);
            }
            targets.mark_used(active_depth.key, 10);

            let redefer = targets.idle_redeferrable_keys(5);
            let redefer_keys: std::collections::HashSet<u64> = redefer.iter().map(|(k, _)| *k).collect();
            assert_eq!(redefer_keys.len(), 1, "only idle depth/stencil stand-ins should be re-deferrable: {redefer_keys:?}");
            assert!(redefer_keys.contains(&standin.key));
            assert!(!redefer_keys.contains(&pure_depth.key));
            assert!(!redefer_keys.contains(&srv_depth.key));
            assert!(!redefer_keys.contains(&storage_color.key));
            assert!(!redefer_keys.contains(&active_depth.key));
            assert!(!redefer_keys.contains(&unmarked_depth.key));
            assert!(!redefer_keys.contains(&aliased_depth.key));

            // WDDM pageable memory priority demotion & restoration: only pure non-SRV attachments
            // and stand-ins are demoted; SRV-bearing and storage targets stay pinned at 1.0.
            if vk.ext_pageable_device_local_memory.is_some() {
                assert_eq!(targets.update_memory_priorities(&vk, 5), (2, 0));
                assert!(targets.get(pure_depth.key).unwrap().is_priority_low());
                assert!(targets.get(standin.key).unwrap().is_priority_low());
                assert!(!targets.get(srv_depth.key).unwrap().is_priority_low());
                assert!(!targets.get(storage_color.key).unwrap().is_priority_low());
                assert!(!targets.get(active_depth.key).unwrap().is_priority_low());
                assert!(!targets.get(unmarked_depth.key).unwrap().is_priority_low());

                targets.restore_priority_if_low(&vk, pure_depth.key);
                assert!(!targets.get(pure_depth.key).unwrap().is_priority_low());

                targets.mark_used(standin.key, 10);
                assert_eq!(targets.update_memory_priorities(&vk, 5), (1, 1));
                assert!(targets.get(pure_depth.key).unwrap().is_priority_low());
                assert!(!targets.get(standin.key).unwrap().is_priority_low());
            }

            // Exact VRAM breakdown & retirement accounting.
            let pure_bytes = targets.get(pure_depth.key).unwrap().alloc_bytes;
            assert!(pure_bytes > 0);
            let bd = targets.vram_breakdown(5);
            assert_eq!(targets.vram_bytes(), bd.total);
            assert_eq!(bd.total, bd.color_rt + bd.depth + bd.storage + bd.standin + bd.retired);
            assert!(bd.depth > 0 && bd.storage > 0 && bd.standin > 0 && bd.idle_bytes > 0);
            assert_eq!(bd.retired, 0);

            targets.ensure_black_default(&vk).unwrap();
            assert!(targets.vram_bytes() > bd.total, "black_default memory must be included in vram_bytes()");

            let before_retire = targets.vram_bytes();
            targets.note_submitted(0);
            assert!(targets.retire_key(pure_depth.key).is_some());
            let bd_ret = targets.vram_breakdown(5);
            assert_eq!(bd_ret.retired, pure_bytes);
            assert_eq!(bd_ret.total, before_retire, "retired image still occupies VRAM until epoch completes");

            targets.retire_slot(0);
            assert_eq!(targets.vram_bytes(), before_retire);
            targets.note_submitted(1);
            targets.retire_slot(1);
            assert_eq!(targets.vram_bytes(), before_retire - pure_bytes);
            assert_eq!(targets.vram_breakdown(5).retired, 0);
        }
        let (e, w) = (validation.error_count(), validation.warning_count());
        assert_eq!((e, w), (0, 0), "VVL messages:\n{}", validation.snapshot_messages().join("\n"));
    }
}
