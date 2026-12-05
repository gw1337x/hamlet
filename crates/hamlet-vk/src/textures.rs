//! Bindless descriptor set 1 + texture/sampler uploads for `hamlet-spv` compiled pipelines.
//!
//! Layout contract (`hamlet_spv::RESOURCE_DESCRIPTOR_SET == 1`):
//!
//! * set 0: empty placeholder layout, so the bindless set sits at index 1;
//! * set 1, bindings `0..=7`: `SAMPLED_IMAGE[16384]`, one per `MimgDim::to_bits()`
//!   (`D1, D2, D3, Cube, D1Array, D2Array, D2Msaa, D2MsaaArray`);
//! * set 1, bindings `8..=15`: `STORAGE_IMAGE[4096]`, binding `8 + dim`;
//! * set 1, binding `16`: `SAMPLER[256]`.
//!
//! Every binding is `PARTIALLY_BOUND | UPDATE_AFTER_BIND` and visible to
//! `VERTEX | FRAGMENT | COMPUTE`. Slot 0 of binding 1 is a 1x1 white texture (magenta with
//! `HAMLET_DEFAULT_TEX_MAGENTA=1`), every slot of binding 5 (`D2Array`) starts as a one-layer
//! array view of it, and slot 0 of binding 16 is a linear/clamp sampler, so a zero index
//! always samples something valid.
//!
//! Uploaded textures carry every mip and array layer: the 2D view (layer 0) goes into
//! binding 1 and the 2D-array view (all layers) into binding 5 at the same index.

use crate::VkContext;
use crate::host_mem::host_visible_alloc;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::{HashMap, HashSet, VecDeque};

/// Descriptor set index of the bindless resource arrays.
pub const RESOURCE_DESCRIPTOR_SET: u32 = 1;
/// Sampled-image bindings `0..SAMPLED_IMAGE_BINDINGS` (binding = `MimgDim::to_bits()`).
pub const SAMPLED_IMAGE_BINDINGS: u32 = 8;
/// First storage-image binding (binding = `8 + MimgDim::to_bits()`).
pub const STORAGE_IMAGE_BINDING_BASE: u32 = 8;
/// Binding of the sampler array.
pub const SAMPLER_BINDING: u32 = 16;
/// Binding of `MimgDim::D2` sampled images.
pub const SAMPLED_IMAGE_2D_BINDING: u32 = 1;
/// Binding of `MimgDim::D2Array` sampled images.
pub const SAMPLED_IMAGE_2D_ARRAY_BINDING: u32 = 5;
/// Binding of `MimgDim::Cube` (`VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`, layerCount = 6 * N).
pub const SAMPLED_IMAGE_CUBE_BINDING: u32 = 3;
/// `MimgDim::D1` / `MimgDim::D1Array` bindings.
pub const SAMPLED_IMAGE_1D_BINDING: u32 = 0;
pub const SAMPLED_IMAGE_1D_ARRAY_BINDING: u32 = 4;
/// Set in the `dxgi_format` argument of the frontend upload calls: the texture is a D3D12
/// `TEXTURE1D` (m6 p3h). It becomes a Vulkan 1D image bound at bindings 0 / 4; before, every
/// 1D view read the default texture.
pub const DXGI_1D_FLAG: u32 = 1 << 31;
pub const MAX_SAMPLED_IMAGES: u32 = 131072;
/// Sampled-image indices `>= FRONTEND_TEXTURE_INDEX_BASE` of binding 1 belong to the
/// frontend (render targets it hands out SRVs for, and every texture the title samples);
/// uploads through the presenter's own API use the indices below.
///
/// m6 p3f: 256 (was 2048). The title's 3D world ran out of the 2,048 frontend indices within
/// one run (500 to 531 SRVs fell back to the default texture, reason `exhausted`), while the
/// presenter's own range holds a handful of textures.
pub const FRONTEND_TEXTURE_INDEX_BASE: u32 = 256;
pub const MAX_STORAGE_IMAGES: u32 = 4096;
/// Storage-image slots `>= ATOMIC64_STORAGE_OFFSET` hold the `R64_UINT` 64-bit atomic twin
/// views of slots `0..ATOMIC64_STORAGE_OFFSET` (`hamlet_spv` adds this offset for 64-bit
/// `image_atomic_*`, mirroring `COMPARE_SAMPLER_OFFSET` for samplers).
pub const ATOMIC64_STORAGE_OFFSET: u32 = MAX_STORAGE_IMAGES / 2;
pub const MAX_SAMPLERS: u32 = 256;
/// Samplers created at fixed indices of binding 16: `(linear, clamp)` for index 0
/// (linear/clamp, also the default), 1 linear/wrap, 2 point/clamp, 3 point/wrap.
pub const FIXED_SAMPLERS: [(bool, bool); 4] = [(true, true), (true, false), (false, true), (false, false)];

/// Sampler indices `>= COMPARE_SAMPLER_OFFSET` are the compare twins of the indices below
/// (`hamlet_spv` adds it for depth-compare instructions).
pub const COMPARE_SAMPLER_OFFSET: u32 = 128;
/// First sampler index the frontend hands out for title samplers (below: [`FIXED_SAMPLERS`]).
pub const TITLE_SAMPLER_BASE: u32 = FIXED_SAMPLERS.len() as u32;

/// A decoded D3D12 / D3D12.X sampler (floats as bits so it can key a cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub mag_linear: bool,
    pub min_linear: bool,
    /// 0 none (mip 0 only), 1 point, 2 linear.
    pub mip: u8,
    /// Max anisotropy (0 or 1 = off).
    pub anisotropy: u8,
    /// 0 weighted average, 1 minimum, 2 maximum.
    pub reduction: u8,
    /// `D3D12_TEXTURE_ADDRESS_MODE` (1 wrap, 2 mirror, 3 clamp, 4 border, 5 mirror once).
    pub address: [u8; 3],
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    pub mip_bias_bits: u32,
    /// `D3D12_COMPARISON_FUNC` (1 never .. 8 always) of the compare twin.
    pub compare_func: u8,
    pub border_bits: [u32; 4],
    pub unnormalized: bool,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            mag_linear: true,
            min_linear: true,
            mip: 2,
            anisotropy: 0,
            reduction: 0,
            address: [3; 3],
            min_lod_bits: 0f32.to_bits(),
            max_lod_bits: f32::MAX.to_bits(),
            mip_bias_bits: 0f32.to_bits(),
            compare_func: 4, // LESS_EQUAL
            border_bits: [0; 4],
            unnormalized: false,
        }
    }
}

fn vk_address(m: u8, mirror_clamp_to_edge: bool) -> vk::SamplerAddressMode {
    match m {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 if mirror_clamp_to_edge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        5 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

/// `D3D12_COMPARISON_FUNC` (1..8) -> Vulkan (`vk = d3d - 1`).
fn vk_compare(f: u8) -> vk::CompareOp {
    vk::CompareOp::from_raw(i32::from(f.clamp(1, 8)) - 1)
}

/// Nearest standard border colour (no `VK_EXT_custom_border_color`).
fn vk_border(bits: [u32; 4]) -> vk::BorderColor {
    let c = bits.map(f32::from_bits);
    let lum = (c[0] + c[1] + c[2]) / 3.0;
    if c[3] < 0.5 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if lum < 0.5 {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    } else {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    }
}

impl SamplerDesc {
    /// The Vulkan create info (`compare` = the depth-compare twin). Unnormalized coordinates
    /// are not representable with mips or anisotropy in Vulkan, so they are dropped.
    pub fn create_info(&self, compare: bool, anisotropy_supported: bool, max_anisotropy: f32) -> vk::SamplerCreateInfo<'static> {
        self.create_info_ext(compare, anisotropy_supported, max_anisotropy, false)
    }

    pub fn create_info_ext(
        &self,
        compare: bool,
        anisotropy_supported: bool,
        max_anisotropy: f32,
        mirror_clamp_to_edge: bool,
    ) -> vk::SamplerCreateInfo<'static> {
        let f = |l: bool| if l { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let min_lod = f32::from_bits(self.min_lod_bits).max(0.0);
        let mut max_lod = f32::from_bits(self.max_lod_bits);
        if !max_lod.is_finite() || max_lod > vk::LOD_CLAMP_NONE {
            max_lod = vk::LOD_CLAMP_NONE;
        }
        if self.mip == 0 {
            max_lod = min_lod; // MIP NONE: the base level only
        }
        let max_lod = max_lod.max(min_lod);
        let aniso = anisotropy_supported && self.anisotropy > 1;
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(f(self.mag_linear))
            .min_filter(f(self.min_linear))
            .mipmap_mode(if self.mip == 2 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(vk_address(self.address[0], mirror_clamp_to_edge))
            .address_mode_v(vk_address(self.address[1], mirror_clamp_to_edge))
            .address_mode_w(vk_address(self.address[2], mirror_clamp_to_edge))
            .mip_lod_bias(f32::from_bits(self.mip_bias_bits).clamp(-15.99, 15.99))
            .anisotropy_enable(aniso)
            .max_anisotropy(if aniso { (self.anisotropy as f32).min(max_anisotropy) } else { 1.0 })
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(vk_border(self.border_bits));
        if compare {
            info = info.compare_enable(true).compare_op(vk_compare(self.compare_func));
        }
        info
    }

    /// Vulkan 1.2 sampler reduction mode (`MIN`/`MAX`) for non-compare samplers.
    /// Returns `None` for weighted-average (`0`) or when `compare` is `true`
    /// (`VUID-VkSamplerCreateInfo-compareEnable-01080` requires `WEIGHTED_AVERAGE` with compare).
    pub fn reduction_mode(&self, compare: bool) -> Option<vk::SamplerReductionMode> {
        if compare {
            return None;
        }
        match self.reduction {
            1 => Some(vk::SamplerReductionMode::MIN),
            2 => Some(vk::SamplerReductionMode::MAX),
            _ => None,
        }
    }
}



/// Vulkan format and copy geometry for a DXGI format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexelFormat {
    pub vk: vk::Format,
    /// Block edge in texels (1 for uncompressed, 4 for BC).
    pub block: u32,
    /// Bytes per block (per texel when `block == 1`).
    pub block_bytes: u32,
}

impl TexelFormat {
    pub fn is_compressed(&self) -> bool {
        self.block > 1
    }

    /// Tightly packed bytes per row of blocks and number of block rows.
    pub fn packed_rows(&self, width: u32, height: u32) -> (usize, usize) {
        let bw = width.div_ceil(self.block) as usize;
        let bh = height.div_ceil(self.block) as usize;
        (bw * self.block_bytes as usize, bh)
    }
}

/// DXGI_FORMAT -> Vulkan format for the formats `upload_texture_2d` accepts. Typeless
/// formats take their UNORM (or float) member; `A8_UNORM` (65) is stored as `R8_UNORM` and
/// read through [`texel_swizzle`].
pub fn dxgi_texel_format(dxgi: u32) -> Option<TexelFormat> {
    let (vk, block, block_bytes) = match dxgi {
        1 | 2 => (vk::Format::R32G32B32A32_SFLOAT, 1, 16),
        3 => (vk::Format::R32G32B32A32_UINT, 1, 16),
        4 => (vk::Format::R32G32B32A32_SINT, 1, 16),
        9 | 10 => (vk::Format::R16G16B16A16_SFLOAT, 1, 8),
        11 => (vk::Format::R16G16B16A16_UNORM, 1, 8),
        12 => (vk::Format::R16G16B16A16_UINT, 1, 8),
        13 => (vk::Format::R16G16B16A16_SNORM, 1, 8),
        14 => (vk::Format::R16G16B16A16_SINT, 1, 8),
        15 | 16 => (vk::Format::R32G32_SFLOAT, 1, 8),
        17 => (vk::Format::R32G32_UINT, 1, 8),
        18 => (vk::Format::R32G32_SINT, 1, 8),
        24 | 25 => (vk::Format::A2B10G10R10_UNORM_PACK32, 1, 4),
        26 => (vk::Format::B10G11R11_UFLOAT_PACK32, 1, 4),
        27 | 28 => (vk::Format::R8G8B8A8_UNORM, 1, 4),
        29 => (vk::Format::R8G8B8A8_SRGB, 1, 4),
        30 => (vk::Format::R8G8B8A8_UINT, 1, 4),
        31 => (vk::Format::R8G8B8A8_SNORM, 1, 4),
        32 => (vk::Format::R8G8B8A8_SINT, 1, 4),
        33 | 34 => (vk::Format::R16G16_SFLOAT, 1, 4),
        35 => (vk::Format::R16G16_UNORM, 1, 4),
        36 => (vk::Format::R16G16_UINT, 1, 4),
        37 => (vk::Format::R16G16_SNORM, 1, 4),
        38 => (vk::Format::R16G16_SINT, 1, 4),
        39 | 41 => (vk::Format::R32_SFLOAT, 1, 4),
        42 => (vk::Format::R32_UINT, 1, 4),
        43 => (vk::Format::R32_SINT, 1, 4),
        // R9G9B9E5_SHAREDEXP: R 8:0, G 17:9, B 26:18, E 31:27, the same bits as E5B9G9R9.
        67 => (vk::Format::E5B9G9R9_UFLOAT_PACK32, 1, 4),
        48 | 49 => (vk::Format::R8G8_UNORM, 1, 2),
        50 => (vk::Format::R8G8_UINT, 1, 2),
        51 => (vk::Format::R8G8_SNORM, 1, 2),
        52 => (vk::Format::R8G8_SINT, 1, 2),
        53 | 54 => (vk::Format::R16_SFLOAT, 1, 2),
        56 => (vk::Format::R16_UNORM, 1, 2),
        57 => (vk::Format::R16_UINT, 1, 2),
        58 => (vk::Format::R16_SNORM, 1, 2),
        59 => (vk::Format::R16_SINT, 1, 2),
        60 | 61 | 65 => (vk::Format::R8_UNORM, 1, 1),
        62 => (vk::Format::R8_UINT, 1, 1),
        63 => (vk::Format::R8_SNORM, 1, 1),
        64 => (vk::Format::R8_SINT, 1, 1),
        70 | 71 => (vk::Format::BC1_RGBA_UNORM_BLOCK, 4, 8),
        72 => (vk::Format::BC1_RGBA_SRGB_BLOCK, 4, 8),
        73 | 74 => (vk::Format::BC2_UNORM_BLOCK, 4, 16),
        75 => (vk::Format::BC2_SRGB_BLOCK, 4, 16),
        76 | 77 => (vk::Format::BC3_UNORM_BLOCK, 4, 16),
        78 => (vk::Format::BC3_SRGB_BLOCK, 4, 16),
        79 | 80 => (vk::Format::BC4_UNORM_BLOCK, 4, 8),
        81 => (vk::Format::BC4_SNORM_BLOCK, 4, 8),
        82 | 83 => (vk::Format::BC5_UNORM_BLOCK, 4, 16),
        84 => (vk::Format::BC5_SNORM_BLOCK, 4, 16),
        85 => (vk::Format::R5G6B5_UNORM_PACK16, 1, 2),
        // B5G5R5A1: B 4:0, G 9:5, R 14:10, A 15, the same bits as A1R5G5B5_PACK16.
        86 => (vk::Format::A1R5G5B5_UNORM_PACK16, 1, 2),
        87 => (vk::Format::B8G8R8A8_UNORM, 1, 4),
        88 | 92 => (vk::Format::B8G8R8A8_UNORM, 1, 4),
        90 | 91 | 93 => (vk::Format::B8G8R8A8_SRGB, 1, 4),
        94 | 95 => (vk::Format::BC6H_UFLOAT_BLOCK, 4, 16),
        96 => (vk::Format::BC6H_SFLOAT_BLOCK, 4, 16),
        97 | 98 => (vk::Format::BC7_UNORM_BLOCK, 4, 16),
        99 => (vk::Format::BC7_SRGB_BLOCK, 4, 16),
        115 => (vk::Format::A4R4G4B4_UNORM_PACK16, 1, 2),
        _ => return None,
    };
    Some(TexelFormat { vk, block, block_bytes })
}

/// View swizzle for a sampled texture of DXGI `dxgi`: `A8_UNORM` (65, stored as `R8`) reads
/// `(0, 0, 0, R)`; X8 formats read alpha 1; everything else is the identity.
pub fn texel_swizzle(dxgi: u32) -> vk::ComponentMapping {
    let s = vk::ComponentSwizzle::IDENTITY;
    match dxgi {
        65 => vk::ComponentMapping {
            r: vk::ComponentSwizzle::ZERO,
            g: vk::ComponentSwizzle::ZERO,
            b: vk::ComponentSwizzle::ZERO,
            a: vk::ComponentSwizzle::R,
        },
        88 | 93 => vk::ComponentMapping { r: s, g: s, b: s, a: vk::ComponentSwizzle::ONE },
        _ => vk::ComponentMapping { r: s, g: s, b: s, a: s },
    }
}

/// Repack `data` (rows `row_pitch` bytes apart; 0 = tight) into tightly packed rows.
pub fn pack_rows(fmt: TexelFormat, width: u32, height: u32, data: &[u8], row_pitch: u32) -> Result<Vec<u8>> {
    let (row_bytes, rows) = fmt.packed_rows(width, height);
    let pitch = if row_pitch == 0 { row_bytes } else { row_pitch as usize };
    if pitch < row_bytes {
        bail!("row pitch {pitch} is smaller than one packed row ({row_bytes} bytes)");
    }
    let needed = pitch * (rows - 1) + row_bytes;
    if data.len() < needed {
        bail!("texture data is {} bytes, {width}x{height} needs {needed}", data.len());
    }
    if pitch == row_bytes {
        return Ok(data[..row_bytes * rows].to_vec());
    }
    let mut out = Vec::with_capacity(row_bytes * rows);
    for r in 0..rows {
        out.extend_from_slice(&data[r * pitch..r * pitch + row_bytes]);
    }
    Ok(out)
}

/// Pooled `DEVICE_LOCAL` block size (32 MiB) for large sub-allocated texture images.
pub const VRAM_POOL_BLOCK_BYTES: u64 = 32 << 20;
/// Size threshold (64 KiB) separating small long-lived textures into their own 16 MiB pool tier
/// so tiny permanent assets never pin 32 MiB blocks of transient streamed textures.
pub const VRAM_SMALL_THRESHOLD: u64 = 64 << 10;
/// Pooled `DEVICE_LOCAL` block size (16 MiB) for small (`<= 64 KiB`) textures.
pub const VRAM_SMALL_BLOCK_BYTES: u64 = 16 << 20;
/// Images larger than this get a dedicated `VkDeviceMemory` allocation so large transients return
/// VRAM to the OS immediately on free.
pub const VRAM_DEDICATED_THRESHOLD: u64 = 4 << 20;
/// Minimum ReBAR (`DEVICE_LOCAL | HOST_VISIBLE`) heap size (1 GiB) required to use ReBAR for
/// texture staging chunks (avoids exhausting legacy 256 MiB BAR windows).
const MIN_REBAR_HEAP_BYTES: u64 = 1 << 30;

/// One allocation returned by [`VramPool`] (either sub-allocated inside a block or dedicated).
struct VramAlloc {
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    block_idx: Option<usize>,
}

/// Maximum completely-empty VRAM pool blocks retained per `(memory_type, tier)` for reuse before
/// returning surplus empty blocks to Vulkan (`vkFreeMemory`).
const VRAM_POOL_MAX_IDLE_BLOCKS: usize = 1;

struct VramBlock {
    memory: vk::DeviceMemory,
    memory_type: u32,
    small_tier: bool,
    size: u64,
    free_bytes: u64,
    /// Sorted disjoint `(offset, len)` free intervals within the block.
    free: Vec<(u64, u64)>,
}

impl VramBlock {
    fn is_empty(&self) -> bool {
        self.free.len() == 1 && self.free[0] == (0, self.size)
    }
}

/// Simple first-fit `DEVICE_LOCAL` block sub-allocator with coalescing free lists for bindless
/// texture images, eliminating per-texture `vkAllocateMemory` WDDM overhead.
struct VramPool {
    granularity: u64,
    blocks: Vec<Option<VramBlock>>,
    peak_blocks: usize,
    suballoc_count: u64,
    dedicated_count: u64,
    dedicated_bytes: u64,
    freed_blocks: u64,
}

impl VramPool {
    fn new(granularity: u64) -> Self {
        Self {
            granularity: granularity.max(256),
            blocks: Vec::new(),
            peak_blocks: 0,
            suballoc_count: 0,
            dedicated_count: 0,
            dedicated_bytes: 0,
            freed_blocks: 0,
        }
    }

    fn live_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_some()).count()
    }

    /// `(pool_committed, pool_used, pool_small_blocks, pool_large_blocks, dedicated_bytes)`.
    fn vram_stats(&self) -> (u64, u64, usize, usize, u64) {
        let mut committed = 0u64;
        let mut used = 0u64;
        let mut small_blocks = 0usize;
        let mut large_blocks = 0usize;
        for b in self.blocks.iter().flatten() {
            committed = committed.saturating_add(b.size);
            used = used.saturating_add(b.size.saturating_sub(b.free_bytes));
            if b.small_tier {
                small_blocks += 1;
            } else {
                large_blocks += 1;
            }
        }
        (committed, used, small_blocks, large_blocks, self.dedicated_bytes)
    }

    fn alloc(&mut self, vk: &VkContext, d: &ash::Device, reqs: vk::MemoryRequirements) -> Result<VramAlloc> {
        let mem_type = vk.find_memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let align = reqs.alignment.max(self.granularity).max(256);
        let size = reqs.size.max(1);
        let want_small = size <= VRAM_SMALL_THRESHOLD;
        let tier_block_bytes = if want_small { VRAM_SMALL_BLOCK_BYTES } else { VRAM_POOL_BLOCK_BYTES };
        let max_block = tier_block_bytes.min(vk.caps.max_memory_allocation_size);
        if size > VRAM_DEDICATED_THRESHOLD || size > max_block {
            let info = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_type);
            let memory = unsafe { d.allocate_memory(&info, None) }.context("vkAllocateMemory (texture dedicated)")?;
            self.dedicated_count += 1;
            self.dedicated_bytes = self.dedicated_bytes.saturating_add(reqs.size);
            return Ok(VramAlloc { memory, offset: 0, size: reqs.size, block_idx: None });
        }
        // Fullest-fit within the matching `(mem_type, small_tier)` class so sparse blocks drain
        // to empty and return VRAM to Vulkan instead of staying pinned by stray allocations.
        let mut best: Option<(usize, u64)> = None;
        for (bi, slot) in self.blocks.iter().enumerate() {
            let Some(block) = slot.as_ref() else { continue };
            if block.memory_type != mem_type || block.small_tier != want_small || block.free_bytes < size {
                continue;
            }
            if best.is_some_and(|(_, fb)| block.free_bytes >= fb) {
                continue;
            }
            if can_fit_aligned(&block.free, size, align) {
                best = Some((bi, block.free_bytes));
            }
        }
        if let Some((bi, _)) = best
            && let Some(block) = self.blocks[bi].as_mut()
            && let Some(offset) = take_free_interval(&mut block.free, size, align)
        {
            block.free_bytes = block.free_bytes.saturating_sub(size);
            self.suballoc_count += 1;
            return Ok(VramAlloc { memory: block.memory, offset, size, block_idx: Some(bi) });
        }
        let block_size = max_block.max(size);
        let info = vk::MemoryAllocateInfo::default().allocation_size(block_size).memory_type_index(mem_type);
        let memory = match unsafe { d.allocate_memory(&info, None) } {
            Ok(m) => m,
            Err(_) if block_size > reqs.size => {
                // VRAM pressure fallback: try an exact-size dedicated allocation before failing.
                let exact = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_type);
                let mem = unsafe { d.allocate_memory(&exact, None) }.context("vkAllocateMemory (texture fallback)")?;
                self.dedicated_count += 1;
                self.dedicated_bytes = self.dedicated_bytes.saturating_add(reqs.size);
                return Ok(VramAlloc { memory: mem, offset: 0, size: reqs.size, block_idx: None });
            }
            Err(e) => return Err(e).context("vkAllocateMemory (texture pool block)"),
        };
        let mut free = Vec::new();
        if size < block_size {
            free.push((size, block_size - size));
        }
        let new_block = VramBlock {
            memory,
            memory_type: mem_type,
            small_tier: want_small,
            size: block_size,
            free_bytes: block_size - size,
            free,
        };
        let bi = if let Some(pos) = self.blocks.iter().position(|b| b.is_none()) {
            self.blocks[pos] = Some(new_block);
            pos
        } else {
            let pos = self.blocks.len();
            self.blocks.push(Some(new_block));
            pos
        };
        let live = self.live_blocks();
        if live > self.peak_blocks {
            self.peak_blocks = live;
        }
        self.suballoc_count += 1;
        Ok(VramAlloc { memory, offset: 0, size, block_idx: Some(bi) })
    }

    fn free(&mut self, d: &ash::Device, alloc: VramAlloc) {
        self.free_inner(d, alloc, true);
    }

    /// Return `alloc`'s interval to its pool block immediately without calling `vkFreeMemory` on
    /// newly-empty blocks (caller follows up with [`Self::reclaim_surplus_empty_blocks`] or
    /// [`Self::trim_idle`]). Dedicated allocations are still freed immediately.
    fn free_deferred(&mut self, d: &ash::Device, alloc: VramAlloc) {
        self.free_inner(d, alloc, false);
    }

    fn free_inner(&mut self, d: &ash::Device, alloc: VramAlloc, free_surplus_block: bool) {
        if alloc.memory == vk::DeviceMemory::null() {
            return;
        }
        match alloc.block_idx {
            None => {
                unsafe { d.free_memory(alloc.memory, None) };
                self.dedicated_bytes = self.dedicated_bytes.saturating_sub(alloc.size);
            }
            Some(bi) => {
                let mut became_empty_key = None;
                if let Some(Some(block)) = self.blocks.get_mut(bi) {
                    return_free_interval(&mut block.free, alloc.offset, alloc.size);
                    block.free_bytes = block.free_bytes.saturating_add(alloc.size).min(block.size);
                    if free_surplus_block && block.is_empty() {
                        became_empty_key = Some((block.memory_type, block.small_tier));
                    }
                }
                if let Some((mt, small_tier)) = became_empty_key {
                    let idle_count = self
                        .blocks
                        .iter()
                        .filter(|b| b.as_ref().is_some_and(|x| x.memory_type == mt && x.small_tier == small_tier && x.is_empty()))
                        .count();
                    if idle_count > VRAM_POOL_MAX_IDLE_BLOCKS
                        && let Some(block) = self.blocks[bi].take()
                    {
                        unsafe { d.free_memory(block.memory, None) };
                        self.freed_blocks += 1;
                    }
                }
            }
        }
    }

    /// Free at most `max_frees` surplus completely-empty blocks (preserving
    /// [`VRAM_POOL_MAX_IDLE_BLOCKS`] empty blocks per `(memory_type, small_tier)` class).
    fn reclaim_surplus_empty_blocks(&mut self, d: &ash::Device, max_frees: usize) -> usize {
        if max_frees == 0 {
            return 0;
        }
        let mut idle_counts: Vec<((u32, bool), usize)> = Vec::new();
        for b in self.blocks.iter().flatten() {
            if !b.is_empty() {
                continue;
            }
            let key = (b.memory_type, b.small_tier);
            if let Some((_, c)) = idle_counts.iter_mut().find(|(k, _)| *k == key) {
                *c += 1;
            } else {
                idle_counts.push((key, 1));
            }
        }
        let mut freed = 0usize;
        for slot in &mut self.blocks {
            if freed >= max_frees {
                break;
            }
            let Some(key) = slot.as_ref().filter(|b| b.is_empty()).map(|b| (b.memory_type, b.small_tier)) else {
                continue;
            };
            if let Some((_, c)) = idle_counts.iter_mut().find(|(k, _)| *k == key)
                && *c > VRAM_POOL_MAX_IDLE_BLOCKS
                && let Some(block) = slot.take()
            {
                unsafe { d.free_memory(block.memory, None) };
                self.freed_blocks += 1;
                *c -= 1;
                freed += 1;
            }
        }
        freed
    }

    /// Free every currently-empty pool block immediately (ignoring `VRAM_POOL_MAX_IDLE_BLOCKS`),
    /// returning the total freed bytes. Used during WDDM OOM recovery.
    fn trim_idle(&mut self, d: &ash::Device) -> u64 {
        let mut freed = 0u64;
        for slot in &mut self.blocks {
            if slot.as_ref().is_some_and(VramBlock::is_empty)
                && let Some(block) = slot.take()
            {
                unsafe { d.free_memory(block.memory, None) };
                freed = freed.saturating_add(block.size);
                self.freed_blocks += 1;
            }
        }
        freed
    }

    fn destroy_all(&mut self, d: &ash::Device) {
        for b in self.blocks.drain(..).flatten() {
            unsafe { d.free_memory(b.memory, None) };
        }
    }
}

/// `true` if `free` contains an interval holding `size` bytes aligned to `align`.
fn can_fit_aligned(free: &[(u64, u64)], size: u64, align: u64) -> bool {
    free.iter().any(|&(off, len)| {
        let aligned = off.next_multiple_of(align);
        aligned.checked_add(size).zip(off.checked_add(len)).is_some_and(|(end, iv_end)| end <= iv_end)
    })
}

/// First-fit aligned allocation from a sorted disjoint free-interval list.
fn take_free_interval(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    for i in 0..free.len() {
        let (off, len) = free[i];
        let aligned = off.next_multiple_of(align);
        let end = aligned.checked_add(size)?;
        let iv_end = off.checked_add(len)?;
        if end <= iv_end {
            let prefix = aligned - off;
            let suffix = iv_end - end;
            match (prefix > 0, suffix > 0) {
                (false, false) => {
                    free.remove(i);
                }
                (true, false) => {
                    free[i] = (off, prefix);
                }
                (false, true) => {
                    free[i] = (end, suffix);
                }
                (true, true) => {
                    free[i] = (off, prefix);
                    free.insert(i + 1, (end, suffix));
                }
            }
            return Some(aligned);
        }
    }
    None
}

/// Return `[offset, offset + size)` to a sorted disjoint free-interval list and coalesce neighbors.
fn return_free_interval(free: &mut Vec<(u64, u64)>, offset: u64, size: u64) {
    if size == 0 {
        return;
    }
    let idx = free.partition_point(|&(o, _)| o < offset);
    free.insert(idx, (offset, size));
    // Coalesce with next interval.
    if idx + 1 < free.len() && free[idx].0 + free[idx].1 == free[idx + 1].0 {
        free[idx].1 += free[idx + 1].1;
        free.remove(idx + 1);
    }
    // Coalesce with previous interval.
    if idx > 0 && free[idx - 1].0 + free[idx - 1].1 == free[idx].0 {
        free[idx - 1].1 += free[idx].1;
        free.remove(idx);
    }
}

/// Returns the memory type index of a large (`>= 1 GiB`) `DEVICE_LOCAL | HOST_VISIBLE |
/// HOST_COHERENT` ReBAR heap suitable for direct VRAM upload staging rings, if present.
fn detect_large_rebar_mem_type(vk: &VkContext) -> Option<u32> {
    if std::env::var("HAMLET_REBAR_UPLOAD").is_ok_and(|v| v == "0") {
        return None;
    }
    let props = unsafe { vk.instance.get_physical_device_memory_properties(vk.physical_device) };
    let need = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    for i in 0..props.memory_type_count as usize {
        let mt = props.memory_types[i];
        if mt.property_flags.contains(need) {
            let heap = props.memory_heaps[mt.heap_index as usize];
            if heap.size >= MIN_REBAR_HEAP_BYTES {
                return Some(i as u32);
            }
        }
    }
    None
}

/// Allocate `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR staging memory from the verified
/// large ReBAR memory type if compatible with `reqs`, falling back to host-visible system RAM.
/// Returns `(memory, is_rebar)`.
fn stage_visible_alloc(
    vk: &VkContext,
    device: &ash::Device,
    reqs: vk::MemoryRequirements,
    rebar_mem_type: Option<u32>,
) -> Result<(vk::DeviceMemory, bool)> {
    if let Some(mt) = rebar_mem_type {
        if (reqs.memory_type_bits & (1u32 << mt)) != 0 {
            let info = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mt);
            if let Ok(mem) = unsafe { device.allocate_memory(&info, None) } {
                return Ok((mem, true));
            }
        }
    }
    host_visible_alloc(vk, device, reqs, false).map(|m| (m, false))
}

struct Texture {
    image: vk::Image,
    view: vk::ImageView,
    /// 2D-array view of every layer (binding 5).
    view_array: vk::ImageView,
    /// Cube-array view when `width == height && layers >= 6 && layers % 6 == 0` (binding 3).
    view_cube: vk::ImageView,
    alloc: Option<VramAlloc>,
    /// `(width, height, mips, layers, dxgi | DXGI_1D_FLAG)`: a re-upload of the same shape
    /// reuses the image.
    shape: (u32, u32, u32, u32, u32),
    /// A 1D image: its views go to bindings 0 / 4 instead of 1 / 5.
    one_d: bool,
}

/// A texel copy waiting for the next frame's command buffer.
struct PendingUpload {
    index: u32,
    image: vk::Image,
    fmt: TexelFormat,
    width: u32,
    height: u32,
    mips: u32,
    layers: u32,
    data: Vec<u8>,
}

/// Persistently mapped host-visible staging memory of one frame slot.
struct StagingChunk {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    alloc_bytes: u64,
    is_rebar: bool,
}

/// Staging chunk size (a larger upload gets a chunk of its own size).
pub const STAGING_CHUNK_BYTES: u64 = 32 << 20;
/// Staging offsets are aligned to this (covers every texel block size).
const STAGING_ALIGN: u64 = 256;

/// Default (slot 0) texel: white, or magenta with `HAMLET_DEFAULT_TEX_MAGENTA=1` (shows where
/// a view fell back to the default texture).
pub fn default_texel() -> [u8; 4] {
    if std::env::var("HAMLET_DEFAULT_TEX_MAGENTA").is_ok_and(|v| v == "1") { [0xFF, 0x00, 0xFF, 0xFF] } else { [0xFF; 4] }
}

/// Bytes of a tightly packed `width x height` (mip 0) texture with `mips` mips and `layers`
/// layers, stored mip-major (every layer of mip 0, then every layer of mip 1, ...).
pub fn packed_chain_bytes(fmt: TexelFormat, width: u32, height: u32, mips: u32, layers: u32) -> usize {
    (0..mips)
        .map(|m| {
            let (row, rows) = fmt.packed_rows((width >> m).max(1), (height >> m).max(1));
            row * rows * layers as usize
        })
        .sum()
}

/// Exact breakdown of `DEVICE_LOCAL` VRAM committed by [`BindlessResources`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BindlessVramBreakdown {
    pub pool_committed: u64,
    pub pool_used: u64,
    pub pool_small_blocks: usize,
    pub pool_large_blocks: usize,
    pub dedicated: u64,
    pub rebar_staging: u64,
    pub deferred_count: usize,
    pub deferred_bytes: u64,
    pub defaults: u64,
}

/// Owner of the bindless descriptor sets plus every image, view and sampler written into
/// them. Must be dropped before the [`VkContext`] it was created from.
pub struct BindlessResources {
    device: ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    set1_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set0: vk::DescriptorSet,
    /// Per-frame-in-flight bindless set 1 (`FRAMES_IN_FLIGHT` copies). Batched per-frame texture
    /// uploads update and bind only `set1[slot]` after waiting on `slot`'s `in_flight` fence, so
    /// descriptor updates never race with another in-flight command buffer and need zero
    /// cross-slot GPU drains (`wait_for_fences(&others)`). Single-queue FIFO submission guarantees
    /// monotonic `submit_epoch` retirement for deferred texture frees. Immediate writes
    /// (render-target/storage-image creation and unbatched uploads) update unused slots via
    /// `UPDATE_UNUSED_WHILE_PENDING`.
    set1: Vec<vk::DescriptorSet>,
    upload_pool: vk::CommandPool,
    textures: Vec<Texture>,
    /// Textures uploaded at frontend-owned indices (`>= FRONTEND_TEXTURE_INDEX_BASE`).
    frontend: HashMap<u32, Texture>,
    samplers: Vec<vk::Sampler>,
    has_bc: bool,
    /// 1x1 `R32_UINT` storage image in `GENERAL` every storage slot of bindings 9
    /// (2D) and 13 (2D array) points at until a real UAV image is written there.
    /// `R32_UINT` supports both formatless `OpImageWrite` sinks and 32-bit `image_atomic_*`
    /// (`R32ui` `OpImageTexelPointer` on D3D12 null / OOB UAVs).
    default_storage: Option<StorageDefault>,
    /// 1x1 `R64_UINT` storage image in `GENERAL` backing the upper half (`2048..4096`) of
    /// bindings 9 (2D) and 13 (2D array) for 64-bit `image_atomic_*` (and default on OOB).
    default_atomic64: Option<StorageDefault>,
    /// Batched frontend uploads (`HAMLET_TEX_BATCH=0` restores one `submit_and_wait` per
    /// texture and a device wait per replaced slot).
    batched: bool,
    /// Copies recorded at the start of the next frame (`record_pending_uploads`).
    pending_uploads: Vec<PendingUpload>,
    /// Descriptor changes queued since the last submission: `Some` = new image, `None` = back
    /// to default texture. Applied to `self.frontend` on the next `record_pending_uploads`, and
    /// fanned out into `slot_dirty_indices` for every frame slot.
    pending_writes: Vec<(u32, Option<Texture>)>,
    /// Per-frame-slot frontend texture indices whose descriptor in `set1[slot]` needs updating
    /// from the current `self.frontend` entry once `slot`'s fence has completed.
    slot_dirty_indices: Vec<HashSet<u32>>,
    /// m6 p3m4: frontend slots a GPU-owned image (block-compressed copy target) is bound at:
    /// CPU uploads into them are ignored until the slot is reset.
    gpu_owned_slots: HashSet<u32>,
    /// Staging memory per frame slot, reused once that slot's frame fence signalled.
    staging: Vec<(Vec<StagingChunk>, u64)>,
    /// Index of the chunk currently being filled in `staging[slot]` during the current frame.
    staging_active: Vec<usize>,
    /// Consecutive `retire_slot(slot)` calls where surplus staging chunks (`len > 1`) went unused;
    /// surplus chunks are freed once this reaches [`STAGING_SURPLUS_HYSTERESIS_FRAMES`].
    staging_surplus_idle: Vec<u32>,
    /// Monotonic submission epoch incremented on every queue submit; used to retire replaced
    /// textures only after every frame that could still reference them in another `set1[s]`
    /// has completed on the GPU.
    submit_epoch: u64,
    slot_epoch: Vec<u64>,
    completed_epoch: u64,
    /// `(retire_after_epoch, old_texture)` destroyed once `completed_epoch >= retire_after_epoch`.
    deferred_destroys: VecDeque<(u64, Texture)>,
    /// Pooled `DEVICE_LOCAL` VRAM sub-allocator for uploaded texture images.
    vram_pool: VramPool,
    /// Verified large (`>= 1 GiB`) ReBAR memory type for staging chunks, if available.
    rebar_mem_type: Option<u32>,
    /// Default images of the 1D / 3D / cube / MSAA bindings and their storage twins.
    dimension_defaults: Vec<DefaultImage>,
    /// The default 1D and 1D-array views (bindings 0 / 4), to restore a slot.
    d1_defaults: (vk::ImageView, vk::ImageView),
    /// The default 3D view (binding 2), to restore a retired volume alias slot.
    d3_default: vk::ImageView,
    /// The default 1x1x6 cube-array view (binding 3), to restore non-cube slots.
    cube_default: vk::ImageView,
    /// Default 1D / 1D-array storage views (bindings 8 / 12), to restore retired 1D UAV slots.
    s1_defaults: (vk::ImageView, vk::ImageView),
    /// Default 3D storage views (binding 10, regular and 64-bit atomic), to restore retired volume UAV slots.
    s3_default: vk::ImageView,
    s3_atomic64_default: vk::ImageView,
    /// Compare twins and title samplers (destroyed with the set).
    title_samplers: Vec<vk::Sampler>,
}

struct DefaultImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: Vec<vk::ImageView>,
    alloc_bytes: u64,
}

fn destroy_default_image(d: &ash::Device, i: &DefaultImage) {
    unsafe {
        for v in &i.views {
            d.destroy_image_view(*v, None);
        }
        d.destroy_image(i.image, None);
        if i.memory != vk::DeviceMemory::null() {
            d.free_memory(i.memory, None);
        }
    }
}

/// Whether `format` images with `usage` support `samples` (optimal tiling, 2D).
fn supports_samples(vk: &VkContext, format: vk::Format, usage: vk::ImageUsageFlags, samples: vk::SampleCountFlags) -> bool {
    unsafe {
        vk.instance.get_physical_device_image_format_properties(vk.physical_device, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty())
    }
    .is_ok_and(|p| p.sample_counts.contains(samples))
}

struct StorageDefault {
    image: vk::Image,
    view_2d: vk::ImageView,
    view_array: vk::ImageView,
    memory: vk::DeviceMemory,
    alloc_bytes: u64,
}

/// Storage-image bindings that get default descriptors (`MimgDim::D2`, `MimgDim::D2Array`).
pub const STORAGE_IMAGE_2D_BINDING: u32 = STORAGE_IMAGE_BINDING_BASE + 1;
/// Bindings of `MimgDim::D3` (sampled, storage): volume images ([`crate::volumes`]).
pub const SAMPLED_IMAGE_3D_BINDING: u32 = 2;
pub const STORAGE_IMAGE_3D_BINDING: u32 = STORAGE_IMAGE_BINDING_BASE + 2;
pub const STORAGE_IMAGE_2D_ARRAY_BINDING: u32 = STORAGE_IMAGE_BINDING_BASE + 5;

unsafe impl Send for BindlessResources {}

impl BindlessResources {
    pub fn new(vk: &VkContext) -> Result<Self> {
        if !vk.caps.has_bindless {
            bail!("bindless descriptor indexing features are not supported on this device");
        }
        let base_props = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) };
        let rebar_mem_type = detect_large_rebar_mem_type(vk);
        eprintln!(
            "[hamlet-vk] Sprint1Init: eds={} rebar={} (mem_type={:?}) vram_pool_block_mib={}",
            crate::pipeline::eds_enabled(),
            rebar_mem_type.is_some(),
            rebar_mem_type,
            VRAM_POOL_BLOCK_BYTES >> 20
        );
        let n_slots = crate::swapchain::FRAMES_IN_FLIGHT.max(1);
        let mut me = Self {
            device: vk.device.clone(),
            set0_layout: vk::DescriptorSetLayout::null(),
            set1_layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            set0: vk::DescriptorSet::null(),
            set1: Vec::new(),
            upload_pool: vk::CommandPool::null(),
            textures: Vec::new(),
            frontend: HashMap::new(),
            samplers: Vec::new(),
            has_bc: vk.caps.has_bc_textures,
            default_storage: None,
            default_atomic64: None,
            batched: std::env::var("HAMLET_TEX_BATCH").map(|v| v != "0").unwrap_or(true),
            pending_uploads: Vec::new(),
            pending_writes: Vec::new(),
            slot_dirty_indices: (0..n_slots).map(|_| HashSet::new()).collect(),
            gpu_owned_slots: HashSet::new(),
            staging: (0..n_slots).map(|_| (Vec::new(), 0)).collect(),
            staging_active: vec![0; n_slots],
            staging_surplus_idle: vec![0; n_slots],
            submit_epoch: 0,
            slot_epoch: vec![0; n_slots],
            completed_epoch: 0,
            deferred_destroys: VecDeque::new(),
            vram_pool: VramPool::new(base_props.limits.buffer_image_granularity),
            rebar_mem_type,
            dimension_defaults: Vec::new(),
            d1_defaults: (vk::ImageView::null(), vk::ImageView::null()),
            d3_default: vk::ImageView::null(),
            cube_default: vk::ImageView::null(),
            s1_defaults: (vk::ImageView::null(), vk::ImageView::null()),
            s3_default: vk::ImageView::null(),
            s3_atomic64_default: vk::ImageView::null(),
            title_samplers: Vec::new(),
        };
        // From here on `Drop` releases whatever was created.
        me.check_limits(vk)?;
        let d = &me.device;
        me.set0_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None) }
            .context("vkCreateDescriptorSetLayout (set 0)")?;

        let mut bindings = Vec::with_capacity(17);
        for b in 0..SAMPLED_IMAGE_BINDINGS {
            bindings.push(binding(b, vk::DescriptorType::SAMPLED_IMAGE, MAX_SAMPLED_IMAGES));
        }
        for b in 0..SAMPLED_IMAGE_BINDINGS {
            bindings.push(binding(STORAGE_IMAGE_BINDING_BASE + b, vk::DescriptorType::STORAGE_IMAGE, MAX_STORAGE_IMAGES));
        }
        bindings.push(binding(SAMPLER_BINDING, vk::DescriptorType::SAMPLER, MAX_SAMPLERS));
        // UPDATE_UNUSED_WHILE_PENDING: new textures / targets are written into slots no frame in
        // flight samples while an earlier frame is still executing.
        let mut binding_flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        if vk.caps.has_update_unused_while_pending {
            binding_flags |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        }
        let flags = vec![binding_flags; bindings.len()];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set1_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);
        me.set1_layout =
            unsafe { d.create_descriptor_set_layout(&set1_info, None) }.context("vkCreateDescriptorSetLayout (set 1)")?;

        let n_sets = n_slots as u32;
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: n_sets * 8 * MAX_SAMPLED_IMAGES },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: n_sets * 8 * MAX_STORAGE_IMAGES },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: n_sets * MAX_SAMPLERS },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1 + n_sets)
            .pool_sizes(&sizes);
        me.pool = unsafe { d.create_descriptor_pool(&pool_info, None) }.context("vkCreateDescriptorPool (bindless)")?;
        let mut layouts = Vec::with_capacity(1 + n_slots);
        layouts.push(me.set0_layout);
        for _ in 0..n_slots {
            layouts.push(me.set1_layout);
        }
        let alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(me.pool).set_layouts(&layouts);
        let sets = unsafe { d.allocate_descriptor_sets(&alloc) }.context("vkAllocateDescriptorSets (bindless)")?;
        me.set0 = sets[0];
        me.set1 = sets[1..].to_vec();

        let cp_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vk.queue_families.graphics_compute)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        me.upload_pool = unsafe { d.create_command_pool(&cp_info, None) }.context("vkCreateCommandPool (uploads)")?;

        vk.set_object_name(me.set0_layout, "hamlet.bindless.set0_layout");
        vk.set_object_name(me.set1_layout, "hamlet.bindless.set1_layout");
        for (i, &s) in me.set1.iter().enumerate() {
            vk.set_object_name(s, &format!("hamlet.bindless.set1[{i}]"));
        }

        // Slot 0 defaults: 1x1 white D2 texture, linear/clamp sampler.
        let white = me.upload_texture_2d(vk, 1, 1, 28, &default_texel(), 0)?;
        let sampler = me.create_sampler(vk, true, true)?;
        debug_assert_eq!((white, sampler), (0, 0));
        me.fill_frontend_defaults();
        // Fixed samplers 1..3 the frontend's sampler slots name (see FIXED_SAMPLERS).
        for (i, (linear, clamp)) in FIXED_SAMPLERS.iter().enumerate().skip(1) {
            let s = me.create_sampler(vk, *linear, *clamp)?;
            debug_assert_eq!(s as usize, i);
        }
        me.fill_sampler_defaults(vk)?;
        me.create_default_storage(vk)?;
        me.create_dimension_defaults(vk)?;
        Ok(me)
    }

    /// Create the default storage image and point every slot of bindings 9 and 13 at it.
    fn create_default_storage(&mut self, vk: &VkContext) -> Result<()> {
        let d = self.device.clone();
        // `R32_UINT` is guaranteed to support both `STORAGE_IMAGE` and `STORAGE_IMAGE_ATOMIC`,
        // so both formatless `OpImageWrite` and 32-bit `R32ui` `image_atomic_*` on D3D12 null
        // or out-of-bounds UAVs (slot 0) execute safely instead of faulting the GPU.
        let format = vk::Format::R32_UINT;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { d.create_image(&info, None) }.context("vkCreateImage (default storage)")?;
        let mut def = StorageDefault { image, view_2d: vk::ImageView::null(), view_array: vk::ImageView::null(), memory: vk::DeviceMemory::null(), alloc_bytes: 0 };
        let res = (|| -> Result<()> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            def.alloc_bytes = reqs.size;
            let ty = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            def.memory = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(ty), None) }?;
            unsafe { d.bind_image_memory(image, def.memory, 0) }?;
            let view = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(color_range());
            def.view_2d = unsafe { d.create_image_view(&view, None) }?;
            def.view_array = unsafe { d.create_image_view(&view.view_type(vk::ImageViewType::TYPE_2D_ARRAY), None) }?;
            // UNDEFINED -> GENERAL, cleared to zero, once.
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(self.upload_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
            let cmd = unsafe { d.allocate_command_buffers(&alloc) }?[0];
            let r = (|| -> Result<()> {
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(color_range())];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    d.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &[color_range()]);
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(color_range())];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    d.end_command_buffer(cmd)?;
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd)
            })();
            unsafe { d.free_command_buffers(self.upload_pool, &[cmd]) };
            r
        })();
        if let Err(e) = res {
            unsafe {
                for v in [def.view_2d, def.view_array] {
                    if v != vk::ImageView::null() {
                        d.destroy_image_view(v, None);
                    }
                }
                d.destroy_image(image, None);
                if def.memory != vk::DeviceMemory::null() {
                    d.free_memory(def.memory, None);
                }
            }
            return Err(e);
        }
        vk.set_object_name(image, "hamlet.bindless.default_storage");
        let n = MAX_STORAGE_IMAGES as usize;
        for (binding, view) in [(STORAGE_IMAGE_2D_BINDING, def.view_2d), (STORAGE_IMAGE_2D_ARRAY_BINDING, def.view_array)] {
            let infos = vec![vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL); n];
            let writes: Vec<_> = self
                .set1
                .iter()
                .map(|&set1| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set1)
                        .dst_binding(binding)
                        .dst_array_element(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&infos)
                })
                .collect();
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }
        self.default_storage = Some(def);
        if vk.caps.has_image_int64_atomics {
            let r64 = vk::Format::R64_UINT;
            let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, r64) };
            let need = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC;
            if props.optimal_tiling_features.contains(need) {
                let one = vk::Extent3D { width: 1, height: 1, depth: 1 };
                let storage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
                let views = self.create_default_image(
                    vk,
                    vk::ImageType::TYPE_2D,
                    one,
                    1,
                    vk::SampleCountFlags::TYPE_1,
                    r64,
                    storage,
                    vk::ImageLayout::GENERAL,
                    [0.0; 4],
                    &[vk::ImageViewType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY],
                )?;
                let count = MAX_STORAGE_IMAGES - ATOMIC64_STORAGE_OFFSET;
                self.write_all(STORAGE_IMAGE_2D_BINDING, vk::DescriptorType::STORAGE_IMAGE, views[0], vk::ImageLayout::GENERAL, ATOMIC64_STORAGE_OFFSET, count);
                self.write_all(STORAGE_IMAGE_2D_ARRAY_BINDING, vk::DescriptorType::STORAGE_IMAGE, views[1], vk::ImageLayout::GENERAL, ATOMIC64_STORAGE_OFFSET, count);
                // Owned by `dimension_defaults`; store view handles in `default_atomic64` with null image/memory.
                self.default_atomic64 = Some(StorageDefault {
                    image: vk::Image::null(),
                    view_2d: views[0],
                    view_array: views[1],
                    memory: vk::DeviceMemory::null(),
                    alloc_bytes: 0,
                });
            }
        }
        Ok(())
    }

    /// Default images for every binding a shader can index besides 1, 5, 9 and 13, so no
    /// binding ever holds an unwritten descriptor (reading one is undefined and can lose the
    /// device): 1D (0, 4), 3D (2), cube as a 6-layer 2D array (3), 4x MSAA (6, 7) and the
    /// storage twins (8, 10, 11, 12, and 14, 15 with `shaderStorageImageMultisample`).
    /// Binding 1's upload range (1..2048) gets the white default too.
    fn create_dimension_defaults(&mut self, vk: &VkContext) -> Result<()> {
        let texel = default_texel();
        let white = texel.map(|b| b as f32 / 255.0);
        let rgba8 = vk::Format::R8G8B8A8_UNORM;
        // Default storage images use `R32_UINT` so both formatless `OpImageWrite` and 32-bit
        // `R32ui` `image_atomic_*` on null/OOB UAVs (slot 0) are valid.
        let r32u = vk::Format::R32_UINT;
        let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let storage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
        let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let general = vk::ImageLayout::GENERAL;
        let n = MAX_SAMPLED_IMAGES;
        let ns = MAX_STORAGE_IMAGES;
        use vk::ImageViewType as V;
        let one = vk::Extent3D { width: 1, height: 1, depth: 1 };

        let d1 = self.create_default_image(vk, vk::ImageType::TYPE_1D, one, 1, vk::SampleCountFlags::TYPE_1, rgba8, sampled, ro, white, &[V::TYPE_1D, V::TYPE_1D_ARRAY])?;
        self.write_all(0, vk::DescriptorType::SAMPLED_IMAGE, d1[0], ro, 0, n);
        self.write_all(4, vk::DescriptorType::SAMPLED_IMAGE, d1[1], ro, 0, n);
        self.d1_defaults = (d1[0], d1[1]);
        let d3 = self.create_default_image(vk, vk::ImageType::TYPE_3D, one, 1, vk::SampleCountFlags::TYPE_1, rgba8, sampled, ro, white, &[V::TYPE_3D])?;
        self.write_all(2, vk::DescriptorType::SAMPLED_IMAGE, d3[0], ro, 0, n);
        self.d3_default = d3[0];
        // `hamlet-spv` declares sampled cube images as `Dim Cube, Arrayed` (`CUBE_ARRAY`).
        let cube = self.create_default_image(vk, vk::ImageType::TYPE_2D, one, 6, vk::SampleCountFlags::TYPE_1, rgba8, sampled, ro, white, &[V::CUBE_ARRAY])?;
        self.write_all(3, vk::DescriptorType::SAMPLED_IMAGE, cube[0], ro, 0, n);
        self.cube_default = cube[0];
        let ms_usage = sampled | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if supports_samples(vk, rgba8, ms_usage, vk::SampleCountFlags::TYPE_4) {
            let ms = self.create_default_image(vk, vk::ImageType::TYPE_2D, one, 1, vk::SampleCountFlags::TYPE_4, rgba8, ms_usage, ro, white, &[V::TYPE_2D, V::TYPE_2D_ARRAY])?;
            self.write_all(6, vk::DescriptorType::SAMPLED_IMAGE, ms[0], ro, 0, n);
            self.write_all(7, vk::DescriptorType::SAMPLED_IMAGE, ms[1], ro, 0, n);
        } else {
            eprintln!("[hamlet-vk] no 4x sampled default image: bindings 6/7 stay unwritten");
        }
        // Binding 1's upload range: every slot reads white until a texture is uploaded there.
        if let Some(view) = self.textures.first().map(|t| t.view) {
            self.write_all(SAMPLED_IMAGE_2D_BINDING, vk::DescriptorType::SAMPLED_IMAGE, view, ro, 1, FRONTEND_TEXTURE_INDEX_BASE - 1);
        }

        let zero = [0.0; 4];
        let s1 = self.create_default_image(vk, vk::ImageType::TYPE_1D, one, 1, vk::SampleCountFlags::TYPE_1, r32u, storage, general, zero, &[V::TYPE_1D, V::TYPE_1D_ARRAY])?;
        self.write_all(STORAGE_IMAGE_BINDING_BASE, vk::DescriptorType::STORAGE_IMAGE, s1[0], general, 0, ns);
        self.write_all(STORAGE_IMAGE_BINDING_BASE + 4, vk::DescriptorType::STORAGE_IMAGE, s1[1], general, 0, ns);
        self.s1_defaults = (s1[0], s1[1]);
        let s3 = self.create_default_image(vk, vk::ImageType::TYPE_3D, one, 1, vk::SampleCountFlags::TYPE_1, r32u, storage, general, zero, &[V::TYPE_3D])?;
        self.write_all(STORAGE_IMAGE_BINDING_BASE + 2, vk::DescriptorType::STORAGE_IMAGE, s3[0], general, 0, ns);
        self.s3_default = s3[0];
        if vk.caps.has_image_int64_atomics {
            let r64 = vk::Format::R64_UINT;
            let props = unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, r64) };
            let need = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC;
            if props.optimal_tiling_features.contains(need) {
                let s3_64 = self.create_default_image(vk, vk::ImageType::TYPE_3D, one, 1, vk::SampleCountFlags::TYPE_1, r64, storage, general, zero, &[V::TYPE_3D])?;
                self.write_all(STORAGE_IMAGE_BINDING_BASE + 2, vk::DescriptorType::STORAGE_IMAGE, s3_64[0], general, ATOMIC64_STORAGE_OFFSET, ns - ATOMIC64_STORAGE_OFFSET);
                self.s3_atomic64_default = s3_64[0];
            }
        }
        let sc = self.create_default_image(vk, vk::ImageType::TYPE_2D, one, 6, vk::SampleCountFlags::TYPE_1, r32u, storage, general, zero, &[V::TYPE_2D_ARRAY])?;
        self.write_all(STORAGE_IMAGE_BINDING_BASE + 3, vk::DescriptorType::STORAGE_IMAGE, sc[0], general, 0, ns);
        if vk.caps.has_storage_image_multisample && supports_samples(vk, r32u, storage, vk::SampleCountFlags::TYPE_4) {
            let sm = self.create_default_image(vk, vk::ImageType::TYPE_2D, one, 1, vk::SampleCountFlags::TYPE_4, r32u, storage, general, zero, &[V::TYPE_2D, V::TYPE_2D_ARRAY])?;
            self.write_all(STORAGE_IMAGE_BINDING_BASE + 6, vk::DescriptorType::STORAGE_IMAGE, sm[0], general, 0, ns);
            self.write_all(STORAGE_IMAGE_BINDING_BASE + 7, vk::DescriptorType::STORAGE_IMAGE, sm[1], general, 0, ns);
        } else {
            eprintln!("[hamlet-vk] no 4x storage default image: bindings 14/15 stay unwritten");
        }
        Ok(())
    }

    /// Write `view` into `count` slots of `binding` from `first`.
    fn write_all(&self, binding: u32, ty: vk::DescriptorType, view: vk::ImageView, layout: vk::ImageLayout, first: u32, count: u32) {
        let infos = vec![vk::DescriptorImageInfo::default().image_view(view).image_layout(layout); count as usize];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(binding)
                    .dst_array_element(first)
                    .descriptor_type(ty)
                    .image_info(&infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    /// A 1-texel (per layer / sample) image cleared to `clear`, left in `layout`, with one view
    /// per entry of `view_types` (all layers). Returns the views; the image is owned by `self`.
    #[allow(clippy::too_many_arguments)]
    fn create_default_image(
        &mut self,
        vk: &VkContext,
        ty: vk::ImageType,
        extent: vk::Extent3D,
        layers: u32,
        samples: vk::SampleCountFlags,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        layout: vk::ImageLayout,
        clear: [f32; 4],
        view_types: &[vk::ImageViewType],
    ) -> Result<Vec<vk::ImageView>> {
        let d = self.device.clone();
        let mut flags = vk::ImageCreateFlags::empty();
        if view_types.iter().any(|&vt| matches!(vt, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY)) {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { d.create_image(&info, None) }.with_context(|| format!("vkCreateImage (default {ty:?} x{layers})"))?;
        let mut def = DefaultImage { image, memory: vk::DeviceMemory::null(), views: Vec::new(), alloc_bytes: 0 };
        let range = vk::ImageSubresourceRange { layer_count: layers, ..color_range() };
        let res = (|| -> Result<()> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            def.alloc_bytes = reqs.size;
            let mt = vk.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
            def.memory = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mt), None) }?;
            unsafe { d.bind_image_memory(image, def.memory, 0) }?;
            for &vt in view_types {
                let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vt).format(format).subresource_range(range);
                def.views.push(unsafe { d.create_image_view(&vi, None) }?);
            }
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(self.upload_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
            let cmd = unsafe { d.allocate_command_buffers(&alloc) }?[0];
            let r = (|| -> Result<()> {
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    let clear_val = if matches!(format, vk::Format::R32_UINT | vk::Format::R64_UINT) {
                        vk::ClearColorValue { uint32: [0; 4] }
                    } else {
                        vk::ClearColorValue { float32: clear }
                    };
                    d.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear_val, &[range]);
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    d.end_command_buffer(cmd)?;
                }
                vk.submit_and_wait(&vk.graphics_queue, cmd)
            })();
            unsafe { d.free_command_buffers(self.upload_pool, &[cmd]) };
            r
        })();
        if let Err(e) = res {
            destroy_default_image(&d, &def);
            return Err(e);
        }
        vk.set_object_name(image, &format!("hamlet.bindless.default_{ty:?}_x{layers}_{samples:?}"));
        let views = def.views.clone();
        self.dimension_defaults.push(def);
        Ok(views)
    }

    /// Write a UAV image into storage slot `index` of bindings 9 (`view_2d`) and 13
    /// (`view_array`). The image must be in `GENERAL` whenever a dispatch runs; the views stay
    /// owned by the caller. `index` 0 is the default image and cannot be replaced.
    pub fn write_storage_image(&self, index: u32, view_2d: vk::ImageView, view_array: vk::ImageView) -> Result<()> {
        if index == 0 || index >= ATOMIC64_STORAGE_OFFSET {
            bail!("storage index {index} is outside 1..{ATOMIC64_STORAGE_OFFSET}");
        }
        for (binding, view) in [(STORAGE_IMAGE_2D_BINDING, view_2d), (STORAGE_IMAGE_2D_ARRAY_BINDING, view_array)] {
            if view == vk::ImageView::null() {
                continue;
            }
            let infos = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
            let writes: Vec<_> = self
                .set1
                .iter()
                .map(|&set1| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set1)
                        .dst_binding(binding)
                        .dst_array_element(index)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&infos)
                })
                .collect();
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
        Ok(())
    }

    /// Write a 64-bit atomic (`R64_UINT`) twin view into slot `index + ATOMIC64_STORAGE_OFFSET`
    /// of bindings 9 (`view_2d`) and 13 (`view_array`). Null views restore the default `R64_UINT`
    /// image so a slot never holds a non-`R64_UINT` view in the 64-bit atomic half.
    pub fn write_storage_image_atomic64(&self, index: u32, view_2d: vk::ImageView, view_array: vk::ImageView) -> Result<()> {
        if index == 0 || index >= ATOMIC64_STORAGE_OFFSET {
            bail!("atomic64 storage index {index} is outside 1..{ATOMIC64_STORAGE_OFFSET}");
        }
        let slot = index + ATOMIC64_STORAGE_OFFSET;
        let def = self.default_atomic64.as_ref();
        for (binding, view, fallback) in [
            (STORAGE_IMAGE_2D_BINDING, view_2d, def.map(|d| d.view_2d).unwrap_or(vk::ImageView::null())),
            (STORAGE_IMAGE_2D_ARRAY_BINDING, view_array, def.map(|d| d.view_array).unwrap_or(vk::ImageView::null())),
        ] {
            let v = if view != vk::ImageView::null() { view } else { fallback };
            if v == vk::ImageView::null() {
                continue;
            }
            let infos = [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)];
            let writes: Vec<_> = self
                .set1
                .iter()
                .map(|&set1| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set1)
                        .dst_binding(binding)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&infos)
                })
                .collect();
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
        Ok(())
    }

    /// Bind the 3D `R64_UINT` atomic twin view of a 64bpp volume at `storage_index + ATOMIC64_STORAGE_OFFSET`.
    pub fn write_volume_atomic64(&self, storage_index: u32, atomic64_view: vk::ImageView) -> Result<()> {
        if storage_index == 0 || atomic64_view == vk::ImageView::null() {
            return Ok(());
        }
        if storage_index >= ATOMIC64_STORAGE_OFFSET {
            bail!("volume atomic64 storage index {storage_index} is outside 1..{ATOMIC64_STORAGE_OFFSET}");
        }
        let infos = [vk::DescriptorImageInfo::default().image_view(atomic64_view).image_layout(vk::ImageLayout::GENERAL)];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(STORAGE_IMAGE_3D_BINDING)
                    .dst_array_element(storage_index + ATOMIC64_STORAGE_OFFSET)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// Bind the 3D `view` of a volume image (always in `GENERAL`) as the sampled image at
    /// frontend `srv_index` of binding `MimgDim::D3` and as the storage image at `storage_index`
    /// of the 3D storage binding; an index of 0 leaves that binding alone.
    pub fn write_volume(&self, srv_index: u32, storage_index: u32, view: vk::ImageView) -> Result<()> {
        let infos = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        if srv_index != 0 {
            if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&srv_index) {
                bail!("volume texture index {srv_index} is outside the frontend range");
            }
            let writes: Vec<_> = self
                .set1
                .iter()
                .map(|&set1| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set1)
                        .dst_binding(SAMPLED_IMAGE_3D_BINDING)
                        .dst_array_element(srv_index)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&infos)
                })
                .collect();
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
        if storage_index != 0 {
            if storage_index >= MAX_STORAGE_IMAGES {
                bail!("volume storage index {storage_index} is outside 1..{MAX_STORAGE_IMAGES}");
            }
            let writes: Vec<_> = self
                .set1
                .iter()
                .map(|&set1| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set1)
                        .dst_binding(STORAGE_IMAGE_3D_BINDING)
                        .dst_array_element(storage_index)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&infos)
                })
                .collect();
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
        Ok(())
    }

    /// Bind a 1D image written through a UAV (m6 p3j): `view` / `view_array` at the 1D and
    /// 1D-array sampled bindings (`srv_index`) and storage bindings (`storage_index`).
    pub fn write_image_1d(&self, srv_index: u32, storage_index: u32, view: vk::ImageView, view_array: vk::ImageView) -> Result<()> {
        if srv_index != 0 && !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&srv_index) {
            bail!("1D texture index {srv_index} is outside the frontend range");
        }
        if storage_index >= MAX_STORAGE_IMAGES {
            bail!("1D storage index {storage_index} is outside 1..{MAX_STORAGE_IMAGES}");
        }
        let infos = [
            [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)],
            [vk::DescriptorImageInfo::default().image_view(view_array).image_layout(vk::ImageLayout::GENERAL)],
        ];
        let mut writes = Vec::new();
        for &set1 in &self.set1 {
            for (k, info) in infos.iter().enumerate() {
                let off = if k == 0 { 0 } else { 4 };
                if srv_index != 0 {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set1)
                            .dst_binding(SAMPLED_IMAGE_1D_BINDING + off)
                            .dst_array_element(srv_index)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(info),
                    );
                }
                if storage_index != 0 {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set1)
                            .dst_binding(STORAGE_IMAGE_BINDING_BASE + off)
                            .dst_array_element(storage_index)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(info),
                    );
                }
            }
        }
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// Point storage slot `index` back at the default image (its UAV image is going away).
    pub fn reset_storage_image(&self, index: u32) {
        if let Some(def) = &self.default_storage
            && index != 0
            && index < ATOMIC64_STORAGE_OFFSET
        {
            let _ = self.write_storage_image(index, def.view_2d, def.view_array);
            let _ = self.write_storage_image_atomic64(index, vk::ImageView::null(), vk::ImageView::null());
        }
    }

    /// Point 3D or 1D volume storage slot `index` (and its 64-bit atomic twin, if present) back
    /// at the default storage image when its owning volume is retired.
    pub fn reset_volume_storage(&self, index: u32, is_1d: bool) {
        if index == 0 || index >= ATOMIC64_STORAGE_OFFSET {
            return;
        }
        if is_1d {
            let (s1, s1a) = self.s1_defaults;
            if s1 != vk::ImageView::null() {
                let _ = self.write_image_1d(0, index, s1, s1a);
            }
        } else {
            if self.s3_default != vk::ImageView::null() {
                let _ = self.write_volume(0, index, self.s3_default);
            }
            if self.s3_atomic64_default != vk::ImageView::null() {
                let _ = self.write_volume_atomic64(index, self.s3_atomic64_default);
            }
        }
    }

    /// Point 3D or 1D/1D-array sampled binding of frontend `index` in a single NOW-IDLE frame
    /// descriptor set (`set1[frame_slot]`) back at its default view, avoiding in-flight set writes.
    pub fn reset_volume_sampled_in_slot(&self, frame_slot: usize, index: u32, is_1d: bool) {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            return;
        }
        let Some(&set1) = self.set1.get(frame_slot) else {
            return;
        };
        if is_1d {
            self.restore_1d_defaults_to_set(set1, index);
        } else if self.d3_default != vk::ImageView::null() {
            self.write_view_at_set(set1, SAMPLED_IMAGE_3D_BINDING, index, self.d3_default);
        }
    }

    fn check_limits(&self, vk: &VkContext) -> Result<()> {
        let mut di = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut di);
        unsafe { vk.instance.get_physical_device_properties2(vk.physical_device, &mut p2) };
        let checks = [
            ("maxPerStageDescriptorUpdateAfterBindSampledImages", di.max_per_stage_descriptor_update_after_bind_sampled_images, 8 * MAX_SAMPLED_IMAGES),
            ("maxDescriptorSetUpdateAfterBindSampledImages", di.max_descriptor_set_update_after_bind_sampled_images, 8 * MAX_SAMPLED_IMAGES),
            ("maxPerStageDescriptorUpdateAfterBindStorageImages", di.max_per_stage_descriptor_update_after_bind_storage_images, 8 * MAX_STORAGE_IMAGES),
            ("maxDescriptorSetUpdateAfterBindStorageImages", di.max_descriptor_set_update_after_bind_storage_images, 8 * MAX_STORAGE_IMAGES),
            ("maxPerStageDescriptorUpdateAfterBindSamplers", di.max_per_stage_descriptor_update_after_bind_samplers, MAX_SAMPLERS),
            ("maxDescriptorSetUpdateAfterBindSamplers", di.max_descriptor_set_update_after_bind_samplers, MAX_SAMPLERS),
            (
                "maxPerStageUpdateAfterBindResources",
                di.max_per_stage_update_after_bind_resources,
                8 * MAX_SAMPLED_IMAGES + 8 * MAX_STORAGE_IMAGES + MAX_SAMPLERS,
            ),
        ];
        for (name, have, need) in checks {
            if have < need {
                bail!("{name} = {have} < {need} required by the bindless layout");
            }
        }
        Ok(())
    }

    pub fn set0_layout(&self) -> vk::DescriptorSetLayout {
        self.set0_layout
    }

    pub fn set1_layout(&self) -> vk::DescriptorSetLayout {
        self.set1_layout
    }

    /// `[set 0, set 1[0]]`, ready for `vkCmdBindDescriptorSets(first_set = 0)`.
    pub fn sets(&self) -> [vk::DescriptorSet; 2] {
        [self.set0, self.set1[0]]
    }

    /// `[set 0, set 1[slot]]` for frame-in-flight `slot`.
    pub fn sets_for_slot(&self, slot: usize) -> [vk::DescriptorSet; 2] {
        [self.set0, self.set1[slot % self.set1.len()]]
    }

    /// Textures written into binding 1 so far (including the slot-0 default).
    pub fn texture_count(&self) -> u32 {
        self.textures.len() as u32
    }

    /// Samplers written into binding 16 so far (including the slot-0 default).
    pub fn sampler_count(&self) -> u32 {
        self.samplers.len() as u32
    }

    /// Upload a single-mip 2D texture and write it into binding 1 (`MimgDim::D2`) at a fresh
    /// index, which is returned. `row_pitch` is the byte distance between rows (of 4x4 blocks
    /// for BC formats); 0 means tightly packed.
    pub fn upload_texture_2d(
        &mut self,
        vk: &VkContext,
        width: u32,
        height: u32,
        dxgi_format: u32,
        data: &[u8],
        row_pitch: u32,
    ) -> Result<u32> {
        let index = self.textures.len() as u32;
        if index >= FRONTEND_TEXTURE_INDEX_BASE {
            bail!("bindless binding 1 upload range is full ({FRONTEND_TEXTURE_INDEX_BASE} textures)");
        }
        let fmt = dxgi_texel_format(dxgi_format).with_context(|| format!("unsupported DXGI format {dxgi_format}"))?;
        let packed = pack_rows(fmt, width, height, data, row_pitch)?;
        let tex = self.create_texture(vk, width, height, 1, 1, dxgi_format, &packed)?;
        vk.set_object_name(tex.image, &format!("hamlet.bindless.tex2d[{index}]"));
        self.write_views(index, &tex);
        self.textures.push(tex);
        Ok(index)
    }

    /// Upload a single-mip 2D texture into the frontend-owned `index` of binding 1 (the
    /// index the frontend already wrote into the title's SRV slots). Replaces (and frees,
    /// after the GPU is idle) a texture uploaded at `index` before.
    pub fn upload_frontend_texture_2d(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        dxgi_format: u32,
        data: &[u8],
        row_pitch: u32,
    ) -> Result<()> {
        let fmt = dxgi_texel_format(dxgi_format).with_context(|| format!("unsupported DXGI format {dxgi_format}"))?;
        let packed = pack_rows(fmt, width, height, data, row_pitch)?;
        self.upload_frontend_texture(vk, index, width, height, 1, 1, dxgi_format, &packed)
    }

    /// Upload a texture with `mips` mips and `layers` array layers into the frontend-owned
    /// `index` (binding 1 gets the 2D view of layer 0, binding 5 the 2D-array view). `packed`
    /// is tightly packed and mip-major ([`packed_chain_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_frontend_texture(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: &[u8],
    ) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        if self.gpu_owned_slots.contains(&index) {
            return Ok(());
        }
        if self.batched {
            return self.queue_frontend_upload(vk, index, width, height, mips, layers, dxgi_format, packed.to_vec());
        }
        self.upload_frontend_texture_immediate(vk, index, width, height, mips, layers, dxgi_format, packed)
    }

    /// Zero-copy owned-buffer variant of [`Self::upload_frontend_texture`]: moves `packed`
    /// directly into the batched upload queue without cloning.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_frontend_texture_owned(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: Vec<u8>,
    ) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        if self.gpu_owned_slots.contains(&index) {
            return Ok(());
        }
        if self.batched {
            return self.queue_frontend_upload(vk, index, width, height, mips, layers, dxgi_format, packed);
        }
        self.upload_frontend_texture_immediate(vk, index, width, height, mips, layers, dxgi_format, &packed)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_frontend_texture_immediate(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: &[u8],
    ) -> Result<()> {
        let tex = self.create_texture(vk, width, height, mips, layers, dxgi_format, packed)?;
        vk.set_object_name(
            tex.image,
            &format!("hamlet.bindless.frontend_tex[{index} {width}x{height}x{layers} m{mips} dxgi {dxgi_format}]"),
        );
        if let Some(old) = self.frontend.insert(index, tex) {
            // A frame in flight may still sample the old image through this slot.
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.write_views(index, &self.frontend[&index]);
            destroy_texture(&self.device, &mut self.vram_pool, old);
        } else {
            self.write_views(index, &self.frontend[&index]);
        }
        Ok(())
    }

    /// Point frontend `index` back at the default (white) texture, e.g. when its resource's
    /// texels could not be uploaded.
    pub fn reset_frontend_slot(&mut self, index: u32) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        self.gpu_owned_slots.remove(&index);
        let (white, white_array) = self.textures.first().map(|t| (t.view, t.view_array)).context("default texture missing")?;
        if self.batched {
            self.drop_pending_for(index);
            // Queue the reset so each frame slot updates its own `set1[slot]` after its own
            // fence retires (even if the slot previously held a target/BC view outside `frontend`).
            self.pending_writes.push((index, None));
            return Ok(());
        }
        if let Some(old) = self.frontend.remove(&index) {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.write_default_views(index, white, white_array);
            destroy_texture(&self.device, &mut self.vram_pool, old);
        } else {
            self.write_default_views(index, white, white_array);
        }
        Ok(())
    }

    /// Batched path of [`Self::upload_frontend_texture`]: the copy is recorded at the start of
    /// the next frame. Same shape as the slot's image: the image is reused (no descriptor
    /// change). New shape: a new image, written into the slot once no frame in flight reads it.
    #[allow(clippy::too_many_arguments)]
    fn queue_frontend_upload(
        &mut self,
        vk: &VkContext,
        index: u32,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        mut data: Vec<u8>,
    ) -> Result<()> {
        let fmt = self.check_texture(vk, width, height, mips, layers, dxgi_format)?;
        let need = packed_chain_bytes(fmt, width, height, mips, layers);
        if data.len() < need {
            bail!("texture data is {} bytes, {width}x{height}x{layers} m{mips} needs {need}", data.len());
        }
        data.truncate(need);
        let shape = (width, height, mips, layers, dxgi_format);
        // A newer upload of the slot supersedes a queued one.
        self.pending_uploads.retain(|u| u.index != index);
        let pending_image = self.pending_writes.iter().rev().find(|(i, _)| *i == index).map(|(_, t)| t.as_ref().map(|t| (t.image, t.shape)));
        let image = match pending_image {
            Some(Some((img, s))) if s == shape => img,
            Some(_) => {
                self.drop_pending_for(index);
                self.new_pending_image(vk, index, fmt, shape)?
            }
            None => match self.frontend.get(&index) {
                Some(t) if t.shape == shape => t.image,
                _ => self.new_pending_image(vk, index, fmt, shape)?,
            },
        };
        self.pending_uploads.push(PendingUpload { index, image, fmt, width, height, mips, layers, data });
        Ok(())
    }

    fn new_pending_image(&mut self, vk: &VkContext, index: u32, fmt: TexelFormat, shape: (u32, u32, u32, u32, u32)) -> Result<vk::Image> {
        let (width, height, mips, layers, dxgi_format) = shape;
        let tex = self.create_texture_image(vk, fmt, width, height, mips, layers, dxgi_format)?;
        vk.set_object_name(
            tex.image,
            &format!("hamlet.bindless.frontend_tex[{index} {width}x{height}x{layers} m{mips} dxgi {dxgi_format}]"),
        );
        let image = tex.image;
        self.pending_writes.push((index, Some(tex)));
        Ok(image)
    }

    /// Forget queued work for `index` (its pending image never reached the GPU).
    fn drop_pending_for(&mut self, index: u32) {
        self.pending_uploads.retain(|u| u.index != index);
        let d = self.device.clone();
        let mut keep = Vec::with_capacity(self.pending_writes.len());
        for (i, t) in std::mem::take(&mut self.pending_writes) {
            if i != index {
                keep.push((i, t));
            } else if let Some(t) = t {
                destroy_texture(&d, &mut self.vram_pool, t);
            }
        }
        self.pending_writes = keep;
    }

    /// m6 p3m4: slot `index` is bound to a GPU-owned image: queued CPU uploads and descriptor
    /// writes for it are dropped and later ones ignored until [`Self::reset_frontend_slot`].
    pub fn claim_gpu_slot(&mut self, index: u32) {
        self.gpu_owned_slots.insert(index);
        self.drop_pending_for(index);
        for dirty in &mut self.slot_dirty_indices {
            dirty.remove(&index);
        }
    }

    /// Whether any batched frontend descriptor changes are queued.
    pub fn has_pending_writes(&self) -> bool {
        !self.pending_writes.is_empty()
    }

    /// Whether updating descriptors requires draining other in-flight frames. With one `set1`
    /// copy per `FRAMES_IN_FLIGHT`, each slot only updates its own idle `set1[slot]` after
    /// waiting on its own fence, so cross-slot drains are never needed.
    pub fn needs_cross_slot_wait(&self) -> bool {
        self.set1.len() < crate::swapchain::FRAMES_IN_FLIGHT && !self.pending_writes.is_empty()
    }

    /// Uploads and descriptor changes queued for the next frame.
    pub fn pending_upload_count(&self) -> usize {
        self.pending_uploads.len()
    }

    /// Total byte size of uploads currently queued for the next frame.
    pub fn pending_upload_bytes(&self) -> u64 {
        self.pending_uploads.iter().map(|u| u.data.len() as u64).sum()
    }

    /// Free all empty VRAM pool blocks under memory pressure; returns bytes released.
    pub fn trim_idle_memory(&mut self) -> u64 {
        let d = self.device.clone();
        while self.deferred_destroys.front().is_some_and(|(retire_ep, _)| *retire_ep <= self.completed_epoch) {
            if let Some((_, t)) = self.deferred_destroys.pop_front() {
                destroy_texture_deferred(&d, &mut self.vram_pool, t);
            }
        }
        self.vram_pool.trim_idle(&d)
    }

    /// Exact breakdown of `DEVICE_LOCAL` VRAM committed by [`BindlessResources`].
    pub fn vram_breakdown(&self) -> BindlessVramBreakdown {
        let (pool_committed, pool_used, pool_small_blocks, pool_large_blocks, dedicated) =
            self.vram_pool.vram_stats();
        let rebar_staging: u64 = self
            .staging
            .iter()
            .flat_map(|(chunks, _)| chunks.iter())
            .filter(|c| c.is_rebar)
            .map(|c| c.alloc_bytes)
            .sum();
        let deferred_count = self.deferred_destroys.len();
        let deferred_bytes: u64 = self
            .deferred_destroys
            .iter()
            .map(|(_, t)| t.alloc.as_ref().map_or(0, |a| a.size))
            .sum();
        let defaults = self
            .default_storage
            .as_ref()
            .map_or(0, |d| d.alloc_bytes)
            .saturating_add(self.dimension_defaults.iter().map(|i| i.alloc_bytes).sum());
        BindlessVramBreakdown {
            pool_committed,
            pool_used,
            pool_small_blocks,
            pool_large_blocks,
            dedicated,
            rebar_staging,
            deferred_count,
            deferred_bytes,
            defaults,
        }
    }

    /// Total `DEVICE_LOCAL` VRAM currently committed by [`BindlessResources`].
    pub fn vram_bytes(&self) -> u64 {
        let b = self.vram_breakdown();
        b.pool_committed
            .saturating_add(b.dedicated)
            .saturating_add(b.rebar_staging)
            .saturating_add(b.defaults)
    }

    /// Diagnostic summary of pooled VRAM allocations and ReBAR staging state:
    /// `(live_blocks, peak_blocks, freed_blocks, suballoc_count, dedicated_count, rebar)`.
    pub fn vram_pool_stats(&self) -> (usize, usize, u64, u64, u64, bool) {
        (
            self.vram_pool.live_blocks(),
            self.vram_pool.peak_blocks,
            self.vram_pool.freed_blocks,
            self.vram_pool.suballoc_count,
            self.vram_pool.dedicated_count,
            self.rebar_mem_type.is_some(),
        )
    }

    /// Record that frame slot `slot` has just been submitted to the GPU queue.
    pub fn note_submitted(&mut self, slot: usize) {
        self.submit_epoch += 1;
        if let Some(ep) = self.slot_epoch.get_mut(slot) {
            *ep = self.submit_epoch;
        }
    }

    /// The frame that last used staging slot `slot` finished (its fence was waited).
    pub fn retire_slot(&mut self, slot: usize) {
        /// Per-frame cap on deferred texture destructions under normal load; drained uncapped once
        /// the backlog exceeds [`DEFERRED_DESTROYS_UNCAPPED_THRESHOLD`] so dead `VramAlloc`
        /// intervals return immediately to `VramBlock::free` before the next upload burst.
        const MAX_DEFERRED_DESTROYS_PER_FRAME: usize = 512;
        const DEFERRED_DESTROYS_UNCAPPED_THRESHOLD: usize = 1024;
        /// Cap completely-empty `VramPool` block `vkFreeMemory` calls per normal frame to avoid
        /// WDDM stalls while steadily draining surplus blocks across frames.
        const MAX_EMPTY_BLOCK_FREES_PER_FRAME: usize = 2;
        /// Consecutive frames a slot's surplus staging chunks must stay unused before being freed.
        const STAGING_SURPLUS_HYSTERESIS_FRAMES: u32 = 15;

        let d = self.device.clone();
        if let Some(&ep) = self.slot_epoch.get(slot) {
            self.completed_epoch = self.completed_epoch.max(ep);
        }
        let uncapped = self.deferred_destroys.len() > DEFERRED_DESTROYS_UNCAPPED_THRESHOLD;
        let mut destroyed = 0usize;
        while (uncapped || destroyed < MAX_DEFERRED_DESTROYS_PER_FRAME)
            && self.deferred_destroys.front().is_some_and(|(retire_ep, _)| *retire_ep <= self.completed_epoch)
        {
            if let Some((_, t)) = self.deferred_destroys.pop_front() {
                destroy_texture_deferred(&d, &mut self.vram_pool, t);
                destroyed += 1;
            }
        }
        self.vram_pool.reclaim_surplus_empty_blocks(&d, MAX_EMPTY_BLOCK_FREES_PER_FRAME);
        if let Some((chunks, used)) = self.staging.get_mut(slot) {
            let used_surplus = self.staging_active.get(slot).copied().unwrap_or(0) > 0;
            if let Some(active) = self.staging_active.get_mut(slot) {
                *active = 0;
            }
            *used = 0;
            if chunks.len() > 1 {
                if let Some(idle) = self.staging_surplus_idle.get_mut(slot) {
                    if used_surplus {
                        *idle = 0;
                    } else {
                        *idle = idle.saturating_add(1);
                        if *idle >= STAGING_SURPLUS_HYSTERESIS_FRAMES {
                            // Sort ascending so normal-sized chunks stay retained and oversized
                            // spike chunks are freed instead of pinned forever.
                            chunks.sort_by_key(|c| c.size);
                            for c in chunks.drain(1..) {
                                unsafe {
                                    d.destroy_buffer(c.buffer, None);
                                    crate::own_ranges::free(&d, c.memory);
                                }
                            }
                            *idle = 0;
                        }
                    }
                }
            } else if let Some(idle) = self.staging_surplus_idle.get_mut(slot) {
                *idle = 0;
            }
        }
    }

    /// Apply queued descriptor changes to `self.set1[slot]` (which is guaranteed idle because
    /// `slot`'s fence was just waited) and record every queued copy into `cmd`, ahead of the
    /// frame's draws. Replaced textures stay alive until every earlier submitted frame whose
    /// `set1[other]` may still reference them has retired. Staging comes from frame slot `slot`.
    /// Returns `(copies, bytes)`.
    pub fn record_pending_uploads(&mut self, vk: &VkContext, cmd: vk::CommandBuffer, slot: usize) -> (u64, u64) {
        let white = self.textures.first().map(|t| (t.view, t.view_array));
        let retire_after = self.submit_epoch;
        for (index, t) in std::mem::take(&mut self.pending_writes) {
            for dirty in &mut self.slot_dirty_indices {
                dirty.insert(index);
            }
            match t {
                Some(t) => {
                    if let Some(old) = self.frontend.insert(index, t) {
                        self.deferred_destroys.push_back((retire_after, old));
                    }
                }
                None => {
                    if let Some(old) = self.frontend.remove(&index) {
                        self.deferred_destroys.push_back((retire_after, old));
                    }
                }
            }
        }
        // Flush all frontend slots dirty for `slot` onto `self.set1[slot]` in ONE batched
        // `vkUpdateDescriptorSets` call using current live `self.frontend` entries.
        let set_idx = slot % self.set1.len();
        let set1 = self.set1[set_idx];
        let dirty_indices: Vec<u32> = self.slot_dirty_indices[set_idx].drain().collect();
        if !dirty_indices.is_empty() {
            let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(dirty_indices.len() * 6);
            let mut targets: Vec<(u32, u32)> = Vec::with_capacity(dirty_indices.len() * 6);
            let mut push_view = |binding: u32, index: u32, view: vk::ImageView| {
                targets.push((binding, index));
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            };
            let (d1, d1a) = self.d1_defaults;
            for index in dirty_indices {
                if self.gpu_owned_slots.contains(&index) {
                    continue;
                }
                if let Some(t) = self.frontend.get(&index) {
                    if t.one_d {
                        push_view(SAMPLED_IMAGE_1D_BINDING, index, t.view);
                        push_view(SAMPLED_IMAGE_1D_ARRAY_BINDING, index, t.view_array);
                        if let Some((w, wa)) = white {
                            push_view(SAMPLED_IMAGE_2D_BINDING, index, w);
                            push_view(SAMPLED_IMAGE_2D_ARRAY_BINDING, index, wa);
                        }
                        if self.cube_default != vk::ImageView::null() {
                            push_view(SAMPLED_IMAGE_CUBE_BINDING, index, self.cube_default);
                        }
                    } else {
                        push_view(SAMPLED_IMAGE_2D_BINDING, index, t.view);
                        push_view(SAMPLED_IMAGE_2D_ARRAY_BINDING, index, t.view_array);
                        let cube_v = if t.view_cube != vk::ImageView::null() { t.view_cube } else { self.cube_default };
                        if cube_v != vk::ImageView::null() {
                            push_view(SAMPLED_IMAGE_CUBE_BINDING, index, cube_v);
                        }
                        if d1 != vk::ImageView::null() {
                            push_view(SAMPLED_IMAGE_1D_BINDING, index, d1);
                            push_view(SAMPLED_IMAGE_1D_ARRAY_BINDING, index, d1a);
                        }
                    }
                } else if let Some((w, wa)) = white {
                    push_view(SAMPLED_IMAGE_2D_BINDING, index, w);
                    push_view(SAMPLED_IMAGE_2D_ARRAY_BINDING, index, wa);
                    if self.cube_default != vk::ImageView::null() {
                        push_view(SAMPLED_IMAGE_CUBE_BINDING, index, self.cube_default);
                    }
                    if d1 != vk::ImageView::null() {
                        push_view(SAMPLED_IMAGE_1D_BINDING, index, d1);
                        push_view(SAMPLED_IMAGE_1D_ARRAY_BINDING, index, d1a);
                    }
                    if self.d3_default != vk::ImageView::null() {
                        push_view(SAMPLED_IMAGE_3D_BINDING, index, self.d3_default);
                    }
                }
            }
            if !targets.is_empty() {
                let writes: Vec<vk::WriteDescriptorSet<'_>> = targets
                    .iter()
                    .enumerate()
                    .map(|(i, &(binding, index))| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set1)
                            .dst_binding(binding)
                            .dst_array_element(index)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&image_infos[i..i + 1])
                    })
                    .collect();
                unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            }
        }
        let uploads = std::mem::take(&mut self.pending_uploads);
        if uploads.is_empty() {
            return (0, 0);
        }
        let d = self.device.clone();
        let mut to_dst = Vec::with_capacity(uploads.len());
        let mut to_read = Vec::with_capacity(uploads.len());
        let mut copies: Vec<(vk::Buffer, vk::Image, Vec<vk::BufferImageCopy>)> = Vec::with_capacity(uploads.len());
        let mut bytes = 0u64;
        let mut failed = 0u32;
        for u in &uploads {
            let Some((buffer, base)) = self.stage(vk, slot, &u.data) else {
                failed += 1;
                continue;
            };
            bytes += u.data.len() as u64;
            let range = vk::ImageSubresourceRange { level_count: u.mips, layer_count: u.layers, ..color_range() };
            let mut regions = Vec::with_capacity(u.mips as usize);
            let mut offset = base;
            for m in 0..u.mips {
                let (w, h) = ((u.width >> m).max(1), (u.height >> m).max(1));
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: m,
                            base_array_layer: 0,
                            layer_count: u.layers,
                        })
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
                );
                let (row, rows) = u.fmt.packed_rows(w, h);
                offset += (row * rows) as u64 * u.layers as u64;
            }
            // The whole image is rewritten: discard (UNDEFINED). Reads of an earlier frame
            // come first in submission order (execution dependency on every stage).
            to_dst.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(u.image)
                    .subresource_range(range),
            );
            let mut read_stages = vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER;
            if crate::mesh_stage_enabled() {
                read_stages |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
            }
            to_read.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(read_stages)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(u.image)
                    .subresource_range(range),
            );
            copies.push((buffer, u.image, regions));
        }
        if failed > 0 {
            eprintln!("[hamlet-vk] {failed} texture upload(s) dropped: no staging memory");
        }
        if copies.is_empty() {
            return (0, 0);
        }
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
            for (buffer, image, regions) in &copies {
                d.cmd_copy_buffer_to_image(cmd, *buffer, *image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, regions);
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
        }
        (copies.len() as u64, bytes)
    }

    /// Copy `data` into slot `slot`'s staging memory; returns the buffer and offset.
    fn stage(&mut self, vk: &VkContext, slot: usize, data: &[u8]) -> Option<(vk::Buffer, u64)> {
        let len = data.len() as u64;
        let (chunks, used) = self.staging.get_mut(slot)?;
        let active = self.staging_active.get_mut(slot)?;
        // Fill existing retained chunks in order (`0..chunks.len()`) before allocating another.
        let mut fits = false;
        while *active < chunks.len() {
            if used.next_multiple_of(STAGING_ALIGN) + len <= chunks[*active].size {
                fits = true;
                break;
            }
            if *active + 1 < chunks.len() {
                *active += 1;
                *used = 0;
            } else {
                break;
            }
        }
        if !fits {
            let size = len.max(STAGING_CHUNK_BYTES);
            let d = &self.device;
            let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC).sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { d.create_buffer(&info, None) }.ok()?;
            let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
            let (memory, is_rebar) = match stage_visible_alloc(vk, d, reqs, self.rebar_mem_type) {
                Ok(v) => v,
                Err(_) => {
                    unsafe { d.destroy_buffer(buffer, None) };
                    return None;
                }
            };
            let ptr = unsafe {
                if d.bind_buffer_memory(buffer, memory, 0).is_err() {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    return None;
                }
                match crate::own_ranges::map(d, memory, reqs.size, "bindless-staging") {
                    Ok(p) => p.cast::<u8>(),
                    Err(_) => {
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                        return None;
                    }
                }
            };
            vk.set_object_name(buffer, &format!("hamlet.bindless.staging[{slot}]"));
            chunks.push(StagingChunk { buffer, memory, ptr, size, alloc_bytes: reqs.size, is_rebar });
            *active = chunks.len() - 1;
            *used = 0;
        }
        let c = chunks.get(*active)?;
        let off = used.next_multiple_of(STAGING_ALIGN);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), c.ptr.add(off as usize), data.len()) };
        *used = off + len;
        Some((c.buffer, off))
    }

    /// Frontend-index textures uploaded so far.
    pub fn frontend_texture_count(&self) -> usize {
        self.frontend.len()
    }

    /// Both views of `tex` at `index` (bindings 1 and 5, or 0 and 4 for a 1D image); the
    /// other dimension's bindings of the slot get the defaults back (across every `set1`).
    fn write_views(&self, index: u32, tex: &Texture) {
        for &set1 in &self.set1 {
            self.write_views_to_set(set1, index, tex);
        }
    }

    fn write_views_to_set(&self, set1: vk::DescriptorSet, index: u32, tex: &Texture) {
        let white = self.textures.first().map(|t| (t.view, t.view_array));
        if tex.one_d {
            self.write_view_at_set(set1, SAMPLED_IMAGE_1D_BINDING, index, tex.view);
            self.write_view_at_set(set1, SAMPLED_IMAGE_1D_ARRAY_BINDING, index, tex.view_array);
            if let Some((w, wa)) = white {
                self.write_view_at_set(set1, SAMPLED_IMAGE_2D_BINDING, index, w);
                self.write_view_at_set(set1, SAMPLED_IMAGE_2D_ARRAY_BINDING, index, wa);
            }
            if self.cube_default != vk::ImageView::null() {
                self.write_view_at_set(set1, SAMPLED_IMAGE_CUBE_BINDING, index, self.cube_default);
            }
        } else {
            self.write_view_at_set(set1, SAMPLED_IMAGE_2D_BINDING, index, tex.view);
            self.write_view_at_set(set1, SAMPLED_IMAGE_2D_ARRAY_BINDING, index, tex.view_array);
            let cube_v = if tex.view_cube != vk::ImageView::null() { tex.view_cube } else { self.cube_default };
            if cube_v != vk::ImageView::null() {
                self.write_view_at_set(set1, SAMPLED_IMAGE_CUBE_BINDING, index, cube_v);
            }
            self.restore_1d_defaults_to_set(set1, index);
        }
    }

    /// The default views at every binding of slot `index` (2D, 2D array, cube, 1D, 1D array, 3D).
    fn write_default_views(&self, index: u32, white: vk::ImageView, white_array: vk::ImageView) {
        for &set1 in &self.set1 {
            self.write_default_views_to_set(set1, index, white, white_array);
        }
    }

    fn write_default_views_to_set(&self, set1: vk::DescriptorSet, index: u32, white: vk::ImageView, white_array: vk::ImageView) {
        self.write_view_at_set(set1, SAMPLED_IMAGE_2D_BINDING, index, white);
        self.write_view_at_set(set1, SAMPLED_IMAGE_2D_ARRAY_BINDING, index, white_array);
        if self.cube_default != vk::ImageView::null() {
            self.write_view_at_set(set1, SAMPLED_IMAGE_CUBE_BINDING, index, self.cube_default);
        }
        self.restore_1d_defaults_to_set(set1, index);
        if self.d3_default != vk::ImageView::null() {
            self.write_view_at_set(set1, SAMPLED_IMAGE_3D_BINDING, index, self.d3_default);
        }
    }

    fn restore_1d_defaults_to_set(&self, set1: vk::DescriptorSet, index: u32) {
        let (d1, d1a) = self.d1_defaults;
        if d1 != vk::ImageView::null() {
            self.write_view_at_set(set1, SAMPLED_IMAGE_1D_BINDING, index, d1);
            self.write_view_at_set(set1, SAMPLED_IMAGE_1D_ARRAY_BINDING, index, d1a);
        }
    }

    fn write_view_at_set(&self, set1: vk::DescriptorSet, binding: u32, index: u32, view: vk::ImageView) {
        self.write_sampled_to_set(set1, binding, index, view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }

    /// One sampled-image descriptor across every `set1`. The 2D-array view (binding 5) also
    /// goes to the cube binding (`MimgDim::Cube`, addressed as a 6-layer 2D array; m6 p3h).
    fn write_sampled(&self, binding: u32, index: u32, view: vk::ImageView, layout: vk::ImageLayout) {
        for &set1 in &self.set1 {
            self.write_sampled_to_set(set1, binding, index, view, layout);
        }
    }

    fn write_sampled_to_set(&self, set1: vk::DescriptorSet, binding: u32, index: u32, view: vk::ImageView, layout: vk::ImageLayout) {
        let image_infos = [vk::DescriptorImageInfo::default().image_view(view).image_layout(layout)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(binding)
            .dst_array_element(index)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_infos);
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Write the default texture into every frontend index, so a slot whose resource has no
    /// image (yet) samples white instead of an unwritten descriptor.
    fn fill_frontend_defaults(&self) {
        let Some((white, white_array)) = self.textures.first().map(|t| (t.view, t.view_array)) else { return };
        // Binding 5 (`D2Array`): every slot, so an array SRV index 0 samples the default too.
        let all = vec![
            vk::DescriptorImageInfo::default().image_view(white_array).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            MAX_SAMPLED_IMAGES as usize
        ];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(SAMPLED_IMAGE_2D_ARRAY_BINDING)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&all)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        let n = (MAX_SAMPLED_IMAGES - FRONTEND_TEXTURE_INDEX_BASE) as usize;
        let infos = vec![
            vk::DescriptorImageInfo::default().image_view(white).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            n
        ];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(SAMPLED_IMAGE_2D_BINDING)
                    .dst_array_element(FRONTEND_TEXTURE_INDEX_BASE)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Image + views + upload of a 2D texture with `mips` mips and `layers` layers from tightly
    /// packed mip-major data (not yet in any descriptor).
    #[allow(clippy::too_many_arguments)]
    fn create_texture(
        &mut self,
        vk: &VkContext,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
        packed: &[u8],
    ) -> Result<Texture> {
        let fmt = self.check_texture(vk, width, height, mips, layers, dxgi_format)?;
        let need_bytes = packed_chain_bytes(fmt, width, height, mips, layers);
        if packed.len() < need_bytes {
            bail!("texture data is {} bytes, {width}x{height}x{layers} m{mips} needs {need_bytes}", packed.len());
        }
        let tex = self.create_texture_image(vk, fmt, width, height, mips, layers, dxgi_format)?;
        if let Err(e) = self.copy_into(vk, tex.image, fmt, width, height, mips, layers, &packed[..need_bytes]) {
            destroy_texture(&self.device, &mut self.vram_pool, tex);
            return Err(e);
        }
        Ok(tex)
    }

    /// Validate a texture shape and format; returns its texel format.
    fn check_texture(&self, vk: &VkContext, width: u32, height: u32, mips: u32, layers: u32, dxgi_format: u32) -> Result<TexelFormat> {
        let one_d = dxgi_format & DXGI_1D_FLAG != 0;
        let dxgi_format = dxgi_format & !DXGI_1D_FLAG;
        if one_d && height != 1 {
            bail!("1D texture with height {height}");
        }
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            bail!("texture extent {width}x{height} is unusable");
        }
        let max_mips = 32 - width.max(height).leading_zeros();
        if mips == 0 || mips > max_mips || layers == 0 || layers > 2048 {
            bail!("texture {width}x{height} with {mips} mips / {layers} layers is unusable");
        }
        let fmt = dxgi_texel_format(dxgi_format).with_context(|| format!("unsupported DXGI format {dxgi_format}"))?;
        if fmt.is_compressed() && !self.has_bc {
            bail!("BC texture (DXGI {dxgi_format}) but textureCompressionBC is not enabled");
        }
        let props =
            unsafe { vk.instance.get_physical_device_format_properties(vk.physical_device, fmt.vk) };
        let need = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
        if !props.optimal_tiling_features.contains(need) {
            bail!("{:?} cannot be sampled / copied to with optimal tiling", fmt.vk);
        }
        Ok(fmt)
    }

    /// Device-local image + both views of a checked shape (contents undefined).
    #[allow(clippy::too_many_arguments)]
    fn create_texture_image(
        &mut self,
        vk: &VkContext,
        fmt: TexelFormat,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        dxgi_format: u32,
    ) -> Result<Texture> {
        let d = self.device.clone();
        let one_d = dxgi_format & DXGI_1D_FLAG != 0;
        let shape = (width, height, mips, layers, dxgi_format);
        let dxgi_format = dxgi_format & !DXGI_1D_FLAG;

        // Device-local image + views.
        let cube_compat = !one_d && width == height && layers >= 6 && layers % 6 == 0;
        let image_info = vk::ImageCreateInfo::default()
            .flags(if cube_compat { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
            .image_type(if one_d { vk::ImageType::TYPE_1D } else { vk::ImageType::TYPE_2D })
            .format(fmt.vk)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { d.create_image(&image_info, None) }.context("vkCreateImage")?;
        let mut tex = Texture {
            image,
            view: vk::ImageView::null(),
            view_array: vk::ImageView::null(),
            view_cube: vk::ImageView::null(),
            alloc: None,
            shape,
            one_d,
        };
        let range = vk::ImageSubresourceRange { level_count: mips, layer_count: layers, ..color_range() };
        let res = (|| -> Result<()> {
            let reqs = unsafe { d.get_image_memory_requirements(image) };
            let alloc = self.vram_pool.alloc(vk, &d, reqs)?;
            let (mem, off) = (alloc.memory, alloc.offset);
            // Store before binding so `destroy_texture` returns/frees `alloc` if bind fails.
            tex.alloc = Some(alloc);
            unsafe { d.bind_image_memory(image, mem, off) }.context("vkBindImageMemory")?;
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(if one_d { vk::ImageViewType::TYPE_1D } else { vk::ImageViewType::TYPE_2D })
                .format(fmt.vk)
                .components(texel_swizzle(dxgi_format))
                .subresource_range(vk::ImageSubresourceRange { layer_count: 1, ..range });
            tex.view = unsafe { d.create_image_view(&view_info, None) }.context("vkCreateImageView")?;
            let array_info = view_info.view_type(if one_d { vk::ImageViewType::TYPE_1D_ARRAY } else { vk::ImageViewType::TYPE_2D_ARRAY }).subresource_range(range);
            tex.view_array = unsafe { d.create_image_view(&array_info, None) }.context("vkCreateImageView (2D array)")?;
            if cube_compat {
                let cube_info = view_info.view_type(vk::ImageViewType::CUBE_ARRAY).subresource_range(range);
                tex.view_cube = unsafe { d.create_image_view(&cube_info, None) }.context("vkCreateImageView (cube array)")?;
            }
            Ok(())
        })();
        if let Err(e) = res {
            destroy_texture(&d, &mut self.vram_pool, tex);
            return Err(e);
        }
        Ok(tex)
    }

    /// Staging buffer -> image copy with `UNDEFINED -> TRANSFER_DST -> SHADER_READ_ONLY`, one
    /// region per mip covering every layer.
    #[allow(clippy::too_many_arguments)]
    fn copy_into(
        &self,
        vk: &VkContext,
        image: vk::Image,
        fmt: TexelFormat,
        width: u32,
        height: u32,
        mips: u32,
        layers: u32,
        packed: &[u8],
    ) -> Result<()> {
        let d = &self.device;
        let range = vk::ImageSubresourceRange { level_count: mips, layer_count: layers, ..color_range() };
        let mut regions = Vec::with_capacity(mips as usize);
        let mut offset = 0u64;
        for m in 0..mips {
            let (w, h) = ((width >> m).max(1), (height >> m).max(1));
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: m,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
            );
            let (row, rows) = fmt.packed_rows(w, h);
            offset += (row * rows) as u64 * layers as u64;
        }
        let buf_info = vk::BufferCreateInfo::default()
            .size(packed.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging = unsafe { d.create_buffer(&buf_info, None) }.context("vkCreateBuffer (texture staging)")?;
        let mut memory = vk::DeviceMemory::null();
        let mut cmd = vk::CommandBuffer::null();
        let res = (|| -> Result<()> {
            let reqs = unsafe { d.get_buffer_memory_requirements(staging) };
            memory = host_visible_alloc(vk, d, reqs, false)?;
            unsafe {
                d.bind_buffer_memory(staging, memory, 0)?;
                let p = crate::own_ranges::map(d, memory, reqs.size, "texture-staging")?;
                std::ptr::copy_nonoverlapping(packed.as_ptr(), p.cast::<u8>(), packed.len());
                crate::own_ranges::unmap(d, memory);
            }
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.upload_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            cmd = unsafe { d.allocate_command_buffers(&alloc) }?[0];
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                d.begin_command_buffer(cmd, &begin)?;
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
                d.cmd_copy_buffer_to_image(cmd, staging, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
                let mut read_stages = vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER;
                if crate::mesh_stage_enabled() {
                    read_stages |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
                }
                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(read_stages)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
                d.end_command_buffer(cmd)?;
            }
            vk.submit_and_wait(&vk.graphics_queue, cmd)
        })();
        unsafe {
            if cmd != vk::CommandBuffer::null() {
                d.free_command_buffers(self.upload_pool, &[cmd]);
            }
            d.destroy_buffer(staging, None);
            if memory != vk::DeviceMemory::null() {
                d.free_memory(memory, None);
            }
        }
        res
    }

    /// Write `view` (in `SHADER_READ_ONLY_OPTIMAL` whenever a shader samples it) into
    /// binding 1 (`MimgDim::D2`) at the frontend-owned `index`. The view stays owned by the
    /// caller, which must keep it alive while the set can be used.
    pub fn write_frontend_texture_2d(&self, index: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        let image_infos = [vk::DescriptorImageInfo::default().image_view(view).image_layout(layout)];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(SAMPLED_IMAGE_2D_BINDING)
                    .dst_array_element(index)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// [`Self::write_frontend_texture_2d`] for binding 5 (`MimgDim::D2Array`): a 2D-array view
    /// of a presenter target at the same frontend `index` (null views are skipped).
    pub fn write_frontend_texture_2d_array(&self, index: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        if view == vk::ImageView::null() {
            return Ok(());
        }
        self.write_sampled(SAMPLED_IMAGE_2D_ARRAY_BINDING, index, view, layout);
        Ok(())
    }

    /// [`Self::write_frontend_texture_2d`] for binding 3 (`MimgDim::Cube`, `TYPE_CUBE_ARRAY`):
    /// writes `view` when non-null, otherwise restores the default 1x1x6 cube-array view.
    pub fn write_frontend_texture_cube(&self, index: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<()> {
        if !(FRONTEND_TEXTURE_INDEX_BASE..MAX_SAMPLED_IMAGES).contains(&index) {
            bail!("texture index {index} is outside the frontend range");
        }
        if view != vk::ImageView::null() {
            self.write_sampled(SAMPLED_IMAGE_CUBE_BINDING, index, view, layout);
        } else if self.cube_default != vk::ImageView::null() {
            self.write_sampled(SAMPLED_IMAGE_CUBE_BINDING, index, self.cube_default, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        Ok(())
    }

    /// Every sampler slot gets a valid sampler: the fixed samplers' compare twins at
    /// `128..132` (LESS_EQUAL), sampler 0 in the free title slots `4..128` and its twin in
    /// `132..256`.
    fn fill_sampler_defaults(&mut self, vk: &VkContext) -> Result<()> {
        for (i, (linear, clamp)) in FIXED_SAMPLERS.iter().enumerate() {
            let desc = SamplerDesc { mag_linear: *linear, min_linear: *linear, mip: if *linear { 2 } else { 1 }, address: [if *clamp { 3 } else { 1 }; 3], ..SamplerDesc::default() };
            let s = unsafe { self.device.create_sampler(&desc.create_info(true, false, 1.0), None) }.context("vkCreateSampler (compare twin)")?;
            vk.set_object_name(s, &format!("hamlet.bindless.sampler_cmp[{i}]"));
            self.title_samplers.push(s);
            self.write_sampler(COMPARE_SAMPLER_OFFSET + i as u32, s);
        }
        let (base, twin) = (self.samplers[0], self.title_samplers[0]);
        for i in TITLE_SAMPLER_BASE..COMPARE_SAMPLER_OFFSET {
            self.write_sampler(i, base);
            self.write_sampler(COMPARE_SAMPLER_OFFSET + i, twin);
        }
        Ok(())
    }

    fn write_sampler(&self, index: u32, sampler: vk::Sampler) {
        let infos = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(SAMPLER_BINDING)
                    .dst_array_element(index)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    /// A title sampler at frontend `index` (`4..128`) and its compare twin at `index + 128`.
    /// The slot must not be read by a frame in flight (the frontend hands each index out once).
    pub fn create_title_sampler(&mut self, vk: &VkContext, index: u32, desc: &SamplerDesc) -> Result<()> {
        if !(TITLE_SAMPLER_BASE..COMPARE_SAMPLER_OFFSET).contains(&index) {
            bail!("sampler index {index} is outside the title range");
        }
        let max_aniso = unsafe { vk.instance.get_physical_device_properties(vk.physical_device) }.limits.max_sampler_anisotropy;
        let aniso = vk.caps.has_sampler_anisotropy;
        let mut reduction_ci = vk
            .caps
            .has_sampler_filter_minmax
            .then(|| desc.reduction_mode(false))
            .flatten()
            .map(|mode| vk::SamplerReductionModeCreateInfo::default().reduction_mode(mode));
        let mirror_once = vk.caps.has_sampler_mirror_clamp_to_edge;
        let mut s_info = desc.create_info_ext(false, aniso, max_aniso, mirror_once);
        if let Some(ref mut r) = reduction_ci {
            s_info = s_info.push_next(r);
        }
        let s = unsafe { self.device.create_sampler(&s_info, None) }.context("vkCreateSampler (title)")?;
        self.title_samplers.push(s);
        let c = unsafe { self.device.create_sampler(&desc.create_info_ext(true, aniso, max_aniso, mirror_once), None) }.context("vkCreateSampler (title compare)")?;
        self.title_samplers.push(c);
        vk.set_object_name(s, &format!("hamlet.bindless.title_sampler[{index}]"));
        vk.set_object_name(c, &format!("hamlet.bindless.title_sampler_cmp[{index}]"));
        self.write_sampler(index, s);
        self.write_sampler(COMPARE_SAMPLER_OFFSET + index, c);
        Ok(())
    }

    /// Create a sampler (linear or point filtering; clamp-to-edge or wrap addressing) and
    /// write it into binding 16 at a fresh index, which is returned.
    pub fn create_sampler(&mut self, vk: &VkContext, linear: bool, clamp: bool) -> Result<u32> {
        let index = self.samplers.len() as u32;
        if index >= MAX_SAMPLERS {
            bail!("bindless binding 16 is full ({MAX_SAMPLERS} samplers)");
        }
        let (filter, mip) = if linear {
            (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR)
        } else {
            (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST)
        };
        let address = if clamp { vk::SamplerAddressMode::CLAMP_TO_EDGE } else { vk::SamplerAddressMode::REPEAT };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .mipmap_mode(mip)
            .address_mode_u(address)
            .address_mode_v(address)
            .address_mode_w(address)
            .min_lod(0.0)
            .max_lod(vk::LOD_CLAMP_NONE);
        let sampler = unsafe { self.device.create_sampler(&info, None) }.context("vkCreateSampler")?;
        vk.set_object_name(sampler, &format!("hamlet.bindless.sampler[{index}]"));
        let infos = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let writes: Vec<_> = self
            .set1
            .iter()
            .map(|&set1| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set1)
                    .dst_binding(SAMPLER_BINDING)
                    .dst_array_element(index)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&infos)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        self.samplers.push(sampler);
        Ok(index)
    }
}

fn binding(b: u32, ty: vk::DescriptorType, count: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(b)
        .descriptor_type(ty)
        .descriptor_count(count)
        .stage_flags(crate::compiled_stages())
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn destroy_texture(d: &ash::Device, pool: &mut VramPool, t: Texture) {
    destroy_texture_inner(d, pool, t, true);
}

fn destroy_texture_deferred(d: &ash::Device, pool: &mut VramPool, t: Texture) {
    destroy_texture_inner(d, pool, t, false);
}

fn destroy_texture_inner(d: &ash::Device, pool: &mut VramPool, mut t: Texture, free_surplus_block: bool) {
    unsafe {
        if t.view != vk::ImageView::null() {
            d.destroy_image_view(t.view, None);
        }
        if t.view_array != vk::ImageView::null() {
            d.destroy_image_view(t.view_array, None);
        }
        if t.view_cube != vk::ImageView::null() {
            d.destroy_image_view(t.view_cube, None);
        }
        d.destroy_image(t.image, None);
    }
    if let Some(alloc) = t.alloc.take() {
        if free_surplus_block {
            pool.free(d, alloc);
        } else {
            pool.free_deferred(d, alloc);
        }
    }
}

impl Drop for BindlessResources {
    fn drop(&mut self) {
        let d = self.device.clone();
        unsafe {
            let _ = d.device_wait_idle();
        }
        for (_, t) in self.deferred_destroys.drain(..) {
            destroy_texture(&d, &mut self.vram_pool, t);
        }
        for t in self.textures.drain(..) {
            destroy_texture(&d, &mut self.vram_pool, t);
        }
        for (_, t) in self.frontend.drain() {
            destroy_texture(&d, &mut self.vram_pool, t);
        }
        for (_, t) in self.pending_writes.drain(..) {
            if let Some(t) = t {
                destroy_texture(&d, &mut self.vram_pool, t);
            }
        }
        self.vram_pool.destroy_all(&d);
        unsafe {
            for i in self.dimension_defaults.drain(..) {
                destroy_default_image(&d, &i);
            }
            for (chunks, _) in self.staging.drain(..) {
                for c in chunks {
                    d.destroy_buffer(c.buffer, None);
                    crate::own_ranges::free(&d, c.memory);
                }
            }
            for s in self.samplers.drain(..).chain(self.title_samplers.drain(..)) {
                d.destroy_sampler(s, None);
            }
            if let Some(def) = self.default_storage.take() {
                d.destroy_image_view(def.view_2d, None);
                d.destroy_image_view(def.view_array, None);
                d.destroy_image(def.image, None);
                d.free_memory(def.memory, None);
            }
            if self.upload_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.upload_pool, None);
            }
            if self.pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.pool, None);
            }
            if self.set1_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.set1_layout, None);
            }
            if self.set0_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.set0_layout, None);
            }
        }
    }
}

#[cfg(test)]
mod vram_pool_tests {
    use super::*;

    #[test]
    fn free_interval_suballoc_and_coalesce_roundtrip() {
        let mut free = vec![(0u64, 4096u64)];
        let a = take_free_interval(&mut free, 1024, 256).unwrap();
        let b = take_free_interval(&mut free, 512, 512).unwrap();
        let c = take_free_interval(&mut free, 2048, 256).unwrap();
        assert_eq!((a, b, c), (0, 1024, 1536));
        assert_eq!(free, vec![(3584, 512)]);
        // Return middle, then left, then right -> must fully coalesce back to (0, 4096).
        return_free_interval(&mut free, b, 512);
        assert_eq!(free, vec![(1024, 512), (3584, 512)]);
        return_free_interval(&mut free, a, 1024);
        assert_eq!(free, vec![(0, 1536), (3584, 512)]);
        return_free_interval(&mut free, c, 2048);
        assert_eq!(free, vec![(0, 4096)]);
    }

    #[test]
    fn free_interval_preserves_alignment_prefix_gap() {
        let mut free = vec![(256u64, 4096u64)];
        let off = take_free_interval(&mut free, 1024, 1024).unwrap();
        assert_eq!(off, 1024);
        assert_eq!(free, vec![(256, 768), (2048, 2304)]);
        return_free_interval(&mut free, off, 1024);
        assert_eq!(free, vec![(256, 4096)]);
    }

    #[test]
    fn two_tier_fullest_fit_drains_and_frees_large_blocks() {
        let vk = VkContext::new(&crate::VkConfig { enable_validation: false, enable_sync_validation: false, ..Default::default() }).unwrap();
        let d = vk.device.clone();
        let mut pool = VramPool::new(256);
        let reqs_of = |size: u64| vk::MemoryRequirements { size, alignment: 4096, memory_type_bits: u32::MAX };

        // Pin small permanent allocations in the small tier (16 MiB block).
        let small_perm: Vec<_> = (0..4).map(|_| pool.alloc(&vk, &d, reqs_of(16 << 10)).unwrap()).collect();
        // Allocate enough medium/large suballocations (4 MiB each, == VRAM_DEDICATED_THRESHOLD)
        // to span 3 large blocks (32 MiB each -> 8 allocs/block, 17 allocs -> 3 blocks).
        let large_a: Vec<_> = (0..17).map(|_| pool.alloc(&vk, &d, reqs_of(4 << 20)).unwrap()).collect();
        // Small allocations must not share blocks with large allocations.
        let small_blocks: std::collections::HashSet<_> = small_perm.iter().map(|a| a.block_idx).collect();
        let large_blocks: std::collections::HashSet<_> = large_a.iter().map(|a| a.block_idx).collect();
        assert!(small_blocks.is_disjoint(&large_blocks));
        assert!(large_blocks.iter().all(|b| b.is_some()));

        // Allocations > VRAM_DEDICATED_THRESHOLD (4 MiB) must go dedicated and track dedicated_bytes.
        let ded = pool.alloc(&vk, &d, reqs_of(5 << 20)).unwrap();
        assert!(ded.block_idx.is_none());
        assert_eq!(pool.dedicated_bytes, 5 << 20);
        pool.free(&d, ded);
        assert_eq!(pool.dedicated_bytes, 0);

        // Free all large transients with deferred block reclamation -> 3 empty large blocks,
        // throttled to at most 2 vkFreeMemory calls per frame.
        for a in large_a {
            pool.free_deferred(&d, a);
        }
        assert_eq!(pool.freed_blocks, 0);
        let reclaimed = pool.reclaim_surplus_empty_blocks(&d, 2);
        assert_eq!(reclaimed, 2, "expected surplus large blocks freed up to per-frame cap");
        assert_eq!(pool.freed_blocks, 2);
        // Remaining 1 empty large block stays as idle cache until trim_idle().
        assert_eq!(pool.reclaim_surplus_empty_blocks(&d, 2), 0);
        assert_eq!(pool.trim_idle(&d), VRAM_POOL_BLOCK_BYTES);

        for a in small_perm {
            pool.free(&d, a);
        }
        pool.destroy_all(&d);
    }

    #[test]
    fn sampler_reduction_mode_min_max_and_live_vk_create() {
        let mut d = SamplerDesc::default();
        assert_eq!(d.reduction_mode(false), None);
        assert_eq!(d.reduction_mode(true), None);
        d.reduction = 1;
        assert_eq!(d.reduction_mode(false), Some(vk::SamplerReductionMode::MIN));
        assert_eq!(d.reduction_mode(true), None, "compare twin must stay WEIGHTED_AVERAGE");
        d.reduction = 2;
        assert_eq!(d.reduction_mode(false), Some(vk::SamplerReductionMode::MAX));
        assert_eq!(d.reduction_mode(true), None, "compare twin must stay WEIGHTED_AVERAGE");

        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-SamplerReduction".into(),
            enable_validation: true,
            enable_sync_validation: false,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut bindless = BindlessResources::new(&vk).expect("bindless");
            let mut min_desc = SamplerDesc::default();
            min_desc.reduction = 1;
            let mut max_desc = SamplerDesc::default();
            max_desc.reduction = 2;
            bindless.create_title_sampler(&vk, TITLE_SAMPLER_BASE, &min_desc).expect("MIN sampler");
            bindless.create_title_sampler(&vk, TITLE_SAMPLER_BASE + 1, &max_desc).expect("MAX sampler");
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "VVL errors on MIN/MAX samplers: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "VVL warnings on MIN/MAX samplers: {msgs:?}");
    }

    #[test]
    fn retire_slot_budgets_deferred_destroys_and_hysteresis_retains_staging() {
        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-RetireBudget".into(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut bindless = BindlessResources::new(&vk).expect("bindless");
            // Upload 520 distinct textures on slot 0, submit, then replace all 520 with a new shape
            // so 520 deferred destroys are queued for epoch 1.
            let cp = unsafe {
                vk.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(vk.queue_families.graphics_compute)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
            }
            .unwrap();
            let cmd = unsafe {
                vk.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cp)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .unwrap()[0];

            let px4 = vec![0xFFu8; 4 * 4 * 4];
            for i in 0..520u32 {
                bindless
                    .upload_frontend_texture(&vk, FRONTEND_TEXTURE_INDEX_BASE + i, 4, 4, 1, 1, 28, &px4)
                    .unwrap();
            }
            unsafe {
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            let (copies, _) = bindless.record_pending_uploads(&vk, cmd, 0);
            assert_eq!(copies, 520);
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            bindless.note_submitted(0);

            // Replace all 520 with 8x8 -> 520 old textures enter `deferred_destroys` at epoch 1.
            let px8 = vec![0xAAu8; 8 * 8 * 4];
            for i in 0..520u32 {
                bindless
                    .upload_frontend_texture(&vk, FRONTEND_TEXTURE_INDEX_BASE + i, 8, 8, 1, 1, 28, &px8)
                    .unwrap();
            }
            unsafe {
                vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            let (copies2, _) = bindless.record_pending_uploads(&vk, cmd, 1);
            assert_eq!(copies2, 520);
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            bindless.note_submitted(1);
            assert_eq!(bindless.deferred_destroys.len(), 520);

            // First retire_slot destroys at most 512, leaving 8 for the next frame.
            bindless.retire_slot(0);
            assert_eq!(bindless.deferred_destroys.len(), 8, "retire_slot must budget to 512 destroys/frame");
            bindless.retire_slot(1);
            assert_eq!(bindless.deferred_destroys.len(), 0, "remaining 8 must drain on next retire_slot");

            // Allocate a normal staging chunk and an oversized spike chunk on slot 0, and verify
            // 15-frame hysteresis + ascending sort frees the oversized spike chunk and keeps the
            // normal-sized chunk.
            let normal = vec![0u8; STAGING_CHUNK_BYTES as usize];
            let spike_size = STAGING_CHUNK_BYTES + (8 << 20);
            let spike = vec![0u8; spike_size as usize];
            assert!(bindless.stage(&vk, 0, &normal).is_some());
            assert!(bindless.stage(&vk, 0, &spike).is_some());
            assert_eq!(bindless.staging[0].0.len(), 2);
            // Frame 0 used surplus -> idle counter stays 0, both chunks retained.
            bindless.retire_slot(0);
            assert_eq!(bindless.staging[0].0.len(), 2);
            // 14 idle frames -> still retained; 15th idle frame -> spike chunk freed, normal kept.
            for _ in 0..14 {
                bindless.retire_slot(0);
                assert_eq!(bindless.staging[0].0.len(), 2);
            }
            // Place the oversized spike chunk at index 0 to prove ascending sort moves the smaller
            // base chunk to index 0 and evicts the spike chunk.
            bindless.staging[0].0.swap(0, 1);
            assert_eq!(bindless.staging[0].0[0].size, spike_size);
            bindless.retire_slot(0);
            assert_eq!(bindless.staging[0].0.len(), 1, "surplus staging chunk must free after 15 idle frames");
            assert_eq!(
                bindless.staging[0].0[0].size, STAGING_CHUNK_BYTES,
                "ascending sort must retain normal chunk and evict oversized spike chunk"
            );

            unsafe { vk.device.destroy_command_pool(cp, None) };
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "VVL errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "VVL warnings: {msgs:?}");
    }

    #[test]
    fn retire_slot_drains_uncapped_above_1024_and_vram_telemetry_is_exact() {
        let vk = VkContext::new(&crate::VkConfig {
            app_name: "Hamlet-RetireUncapped".into(),
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("Vulkan context");
        let validation = std::sync::Arc::clone(&vk.validation);
        {
            let mut bindless = BindlessResources::new(&vk).expect("bindless");
            let cp = unsafe {
                vk.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(vk.queue_families.graphics_compute)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
            }
            .unwrap();
            let cmd = unsafe {
                vk.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cp)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .unwrap()[0];

            let px4 = vec![0xFFu8; 4 * 4 * 4];
            for i in 0..1050u32 {
                bindless
                    .upload_frontend_texture(&vk, FRONTEND_TEXTURE_INDEX_BASE + i, 4, 4, 1, 1, 28, &px4)
                    .unwrap();
            }
            unsafe {
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            let (copies, _) = bindless.record_pending_uploads(&vk, cmd, 0);
            assert_eq!(copies, 1050);
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            bindless.note_submitted(0);

            let bd0 = bindless.vram_breakdown();
            assert_eq!(
                bindless.vram_bytes(),
                bd0.pool_committed + bd0.dedicated + bd0.rebar_staging + bd0.defaults
            );
            assert!(bd0.pool_committed > 0);
            assert!(bd0.pool_used > 0 && bd0.pool_used <= bd0.pool_committed);
            assert!(bd0.pool_small_blocks >= 1);
            assert!(bd0.defaults > 0);
            assert_eq!(bd0.deferred_count, 0);
            assert_eq!(bd0.deferred_bytes, 0);

            // Replace all 1050 with 8x8 -> 1050 (> 1024) enter deferred_destroys at epoch 1.
            let px8 = vec![0xBBu8; 8 * 8 * 4];
            for i in 0..1050u32 {
                bindless
                    .upload_frontend_texture(&vk, FRONTEND_TEXTURE_INDEX_BASE + i, 8, 8, 1, 1, 28, &px8)
                    .unwrap();
            }
            unsafe {
                vk.device.reset_command_pool(cp, vk::CommandPoolResetFlags::empty()).unwrap();
                vk.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .unwrap();
            }
            let (copies2, _) = bindless.record_pending_uploads(&vk, cmd, 1);
            assert_eq!(copies2, 1050);
            unsafe { vk.device.end_command_buffer(cmd).unwrap() };
            vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
            bindless.note_submitted(1);

            let bd1 = bindless.vram_breakdown();
            assert_eq!(bd1.deferred_count, 1050);
            assert!(bd1.deferred_bytes > 0);

            // Single retire_slot(0) advances completed_epoch to 1; since backlog > 1024, all 1050
            // drain uncapped immediately.
            bindless.retire_slot(0);
            let bd2 = bindless.vram_breakdown();
            assert_eq!(bd2.deferred_count, 0, "backlog > 1024 must drain uncapped in a single retire_slot");
            assert_eq!(bd2.deferred_bytes, 0);
            assert!(bd2.pool_used < bd1.pool_used, "freed suballocations must return to VramBlock::free");

            unsafe { vk.device.destroy_command_pool(cp, None) };
        }
        let msgs = validation.snapshot_messages();
        drop(vk);
        assert_eq!(validation.error_count(), 0, "VVL errors: {msgs:?}");
        assert_eq!(validation.warning_count(), 0, "VVL warnings: {msgs:?}");
    }
}
