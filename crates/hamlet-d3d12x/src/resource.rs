//! `ID3D12Resource`, `ID3D12Heap`, `ID3D12DescriptorHeap`, `ID3D12Fence` and `ID3DBlob`
//! proxies, plus the size/footprint math shared with the device.
//!
//! Memory model: every committed resource, heap and descriptor heap is backed by a real
//! zero-initialised host allocation (64 KiB aligned). A resource's GPU virtual address is
//! the host address of its backing, so `GetGPUVirtualAddress()` is unique, non-zero and
//! aligned, and `Map()` hands out CPU-writable memory at the same location. Placed
//! resources alias their heap's allocation at `HeapOffset`. Reserved (tiled) resources get a
//! unique GPU VA above the 47-bit user range and no CPU backing.

use crate::com::*;
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, iface, obj, rec};
use crate::sys::{self, HostAlloc};
use crate::D3D12XRuntime;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

// ---------------------------------------------------------------------------------------------
// Size / footprint math
// ---------------------------------------------------------------------------------------------

pub const RESOURCE_PLACEMENT_ALIGNMENT: u64 = 64 * 1024;
pub const MSAA_PLACEMENT_ALIGNMENT: u64 = 4 * 1024 * 1024;
pub const TEXTURE_DATA_PITCH_ALIGNMENT: u64 = 256;
pub const TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

/// `(bytes per element-or-block, block dimension)` for a `DXGI_FORMAT` value.
/// Unknown formats default to 4 bytes per texel.
pub fn format_block_info(format: u32) -> (u32, u32) {
    match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 => (4, 1),
        48..=59 => (2, 1),
        60..=66 => (1, 1),
        67..=69 => (4, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 => (16, 4),
        85..=86 => (2, 1),
        87..=93 => (4, 1),
        94..=99 => (16, 4),
        115 => (2, 1),
        _ => (4, 1),
    }
}

/// Hamlet typed-buffer format word (`hamlet_spv::emit::typed_buffer_word`) of the `DXGI_FORMAT`
/// of a typed buffer view (`Buffer<T>` / `RWBuffer<T>`), `None` for formats without one
/// (block-compressed, video, unknown). Typeless formats read as `UINT` of their layout; BGRA
/// reads in memory order.
pub fn typed_buffer_word_of(format: u32) -> Option<u32> {
    use hamlet_spv::emit::{
        TYPED_FLOAT as F, TYPED_PACKED, TYPED_SINT as SI, TYPED_SNORM as SN, TYPED_UINT as UI, TYPED_UNORM as UN,
        TYPED_W8, TYPED_W16, TYPED_W32, typed_buffer_word as w,
    };
    Some(match format {
        // R32G32B32A32 / R32G32B32 / R32G32 / R32 (+ D32)
        1 | 3 => w(TYPED_W32, 4, UI),
        2 => w(TYPED_W32, 4, F),
        4 => w(TYPED_W32, 4, SI),
        5 | 7 => w(TYPED_W32, 3, UI),
        6 => w(TYPED_W32, 3, F),
        8 => w(TYPED_W32, 3, SI),
        15 | 17 => w(TYPED_W32, 2, UI),
        16 => w(TYPED_W32, 2, F),
        18 => w(TYPED_W32, 2, SI),
        39 | 42 => w(TYPED_W32, 1, UI),
        40 | 41 => w(TYPED_W32, 1, F),
        43 => w(TYPED_W32, 1, SI),
        // R16G16B16A16 / R16G16 / R16 (+ D16)
        9 | 12 => w(TYPED_W16, 4, UI),
        10 => w(TYPED_W16, 4, F),
        11 => w(TYPED_W16, 4, UN),
        13 => w(TYPED_W16, 4, SN),
        14 => w(TYPED_W16, 4, SI),
        33 | 36 => w(TYPED_W16, 2, UI),
        34 => w(TYPED_W16, 2, F),
        35 => w(TYPED_W16, 2, UN),
        37 => w(TYPED_W16, 2, SN),
        38 => w(TYPED_W16, 2, SI),
        53 | 57 => w(TYPED_W16, 1, UI),
        54 => w(TYPED_W16, 1, F),
        55 | 56 => w(TYPED_W16, 1, UN),
        58 => w(TYPED_W16, 1, SN),
        59 => w(TYPED_W16, 1, SI),
        // R8G8B8A8 / B8G8R8A8 / B8G8R8X8 / R8G8 / R8 / A8
        27 | 30 => w(TYPED_W8, 4, UI),
        28 | 29 | 87 | 88 | 90 | 91 | 92 | 93 => w(TYPED_W8, 4, UN),
        31 => w(TYPED_W8, 4, SN),
        32 => w(TYPED_W8, 4, SI),
        48 | 50 => w(TYPED_W8, 2, UI),
        49 => w(TYPED_W8, 2, UN),
        51 => w(TYPED_W8, 2, SN),
        52 => w(TYPED_W8, 2, SI),
        60 | 62 => w(TYPED_W8, 1, UI),
        61 | 65 => w(TYPED_W8, 1, UN),
        63 => w(TYPED_W8, 1, SN),
        64 => w(TYPED_W8, 1, SI),
        // R10G10B10A2, R11G11B10_FLOAT
        23 | 25 => w(TYPED_PACKED, 4, UI),
        24 => w(TYPED_PACKED, 4, UN),
        26 => w(TYPED_PACKED, 3, F),
        _ => return None,
    })
}

pub fn mip_count(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels != 0 {
        return desc.mip_levels as u32;
    }
    let depth = if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D { desc.depth_or_array_size as u64 } else { 1 };
    let m = desc.width.max(desc.height as u64).max(depth).max(1);
    64 - m.leading_zeros()
}

pub fn subresource_count(desc: &ResourceDesc) -> u32 {
    if desc.dimension == RESOURCE_DIMENSION_BUFFER {
        return 1;
    }
    let arr = if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D { 1 } else { desc.depth_or_array_size.max(1) as u32 };
    mip_count(desc) * arr
}

/// One subresource's copyable footprint, relative to offset 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubresourceInfo {
    pub footprint: SubresourceFootprint,
    pub num_rows: u32,
    pub row_size_in_bytes: u64,
    pub size_in_bytes: u64,
    pub block_dim: u32,
    pub bytes_per_block: u32,
}

pub fn subresource_info(desc: &ResourceDesc, sub: u32) -> SubresourceInfo {
    if desc.dimension == RESOURCE_DIMENSION_BUFFER {
        let w = desc.width;
        return SubresourceInfo {
            footprint: SubresourceFootprint {
                format: 0,
                width: w.min(u32::MAX as u64) as u32,
                height: 1,
                depth: 1,
                row_pitch: align_up(w, TEXTURE_DATA_PITCH_ALIGNMENT).min(u32::MAX as u64) as u32,
            },
            num_rows: 1,
            row_size_in_bytes: w,
            size_in_bytes: w,
            block_dim: 1,
            bytes_per_block: 1,
        };
    }
    let mips = mip_count(desc).max(1);
    let mip = sub % mips;
    let (bpb, bd) = format_block_info(desc.format);
    let w = ((desc.width >> mip).max(1)) as u32;
    let h = (desc.height >> mip).max(1);
    let d = if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
        ((desc.depth_or_array_size as u32) >> mip).max(1)
    } else {
        1
    };
    let (bw, bh) = (w.div_ceil(bd), h.div_ceil(bd));
    let row = bw as u64 * bpb as u64;
    let pitch = align_up(row, TEXTURE_DATA_PITCH_ALIGNMENT);
    SubresourceInfo {
        footprint: SubresourceFootprint {
            format: desc.format,
            width: if bd > 1 { bw * bd } else { w },
            height: if bd > 1 { bh * bd } else { h },
            depth: d,
            row_pitch: pitch.min(u32::MAX as u64) as u32,
        },
        num_rows: bh,
        row_size_in_bytes: row,
        size_in_bytes: pitch * bh as u64 * d as u64,
        block_dim: bd,
        bytes_per_block: bpb,
    }
}

/// `GetCopyableFootprints` semantics: placed footprints for `[first, first+num)`.
pub fn copyable_footprints(
    desc: &ResourceDesc,
    first: u32,
    num: u32,
    base_offset: u64,
) -> (Vec<(PlacedSubresourceFootprint, SubresourceInfo)>, u64) {
    let mut out = Vec::with_capacity(num as usize);
    let mut off = base_offset;
    for i in 0..num {
        let info = subresource_info(desc, first + i);
        if desc.dimension != RESOURCE_DIMENSION_BUFFER {
            off = align_up(off, TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        }
        out.push((PlacedSubresourceFootprint { offset: off, footprint: info.footprint }, info));
        off += info.size_in_bytes;
    }
    (out, off - base_offset)
}

/// `D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT`.
pub const SMALL_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 4 * 1024;

/// `GetResourceAllocationInfo` for a single desc: non-zero, aligned size and alignment, as the
/// console answers it (milestone 6 phase 2G; `HAMLET_ALLOC_LINEAR=1` restores the old linear
/// answer for A/B checks).
///
/// Single-sample 2D textures that are not render or depth targets are sized as the GFX10
/// swizzled surface the console allocates (whole blocks, tail block included, every slice):
/// `SW_4KB_S` when the desc asks for it (`XG_TEXTURE_LAYOUT` `0x105`) or when the layout is
/// left to the device and the caller asks for 4 KiB placement of a texture small enough for it
/// ([`small_4kb_eligible`]); otherwise a 64 KiB mode. Only a 4 KiB-placed answer carries
/// `Alignment = 0x1000`; everything else is 64 KiB aligned with a size rounded up to 64 KiB.
/// The title's files are cut to these sizes: with the old 64 KiB-rounded linear size its
/// stream records read past the end of a texture's blocks into the next texture's (measured,
/// `m6_p2g_results.md` 1).
pub fn allocation_info(desc: &ResourceDesc) -> ResourceAllocationInfo {
    if !alloc_linear()
        && let Some(info) = console_texture_allocation(desc)
    {
        return info;
    }
    let mut info = allocation_info_linear(desc);
    if !alloc_linear() && info.alignment < RESOURCE_PLACEMENT_ALIGNMENT {
        // Only the console-sized textures above are placed at 4 KiB.
        info.alignment = RESOURCE_PLACEMENT_ALIGNMENT;
        info.size_in_bytes = align_up(info.size_in_bytes, RESOURCE_PLACEMENT_ALIGNMENT);
    }
    info
}

/// `false` unless `HAMLET_ALLOC_LINEAR=1`.
pub fn alloc_linear() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_ALLOC_LINEAR").is_ok_and(|v| v == "1"))
}

/// `true` when the device places a layout-`0` texture at 4 KiB for a caller that asks for it:
/// the whole `SW_4KB_S` surface fits in one 64 KiB block (the D3D12 small-resource rule, 16
/// 4 KiB tiles).
pub fn small_4kb_eligible(desc: &ResourceDesc) -> bool {
    gfx10_texture_bytes(desc, crate::gfx10_tiling::SwMode::S4KS).is_some_and(|b| b <= RESOURCE_PLACEMENT_ALIGNMENT)
}

/// Bytes of every slice of a single-sample 2D texture laid out in GFX10 `mode`.
pub fn gfx10_texture_bytes(desc: &ResourceDesc, mode: crate::gfx10_tiling::SwMode) -> Option<u64> {
    use crate::gfx10_tiling as g;
    if desc.dimension != RESOURCE_DIMENSION_TEXTURE2D || desc.sample_desc.count > 1 {
        return None;
    }
    let (bpe, block) = format_block_info(desc.format);
    let eq = g::equation(mode, bpe, true)?;
    let (w, h) = g::element_extent(desc.width, desc.height, block);
    let l = g::layout_2d(&eq, w, h, mip_count(desc).max(1));
    Some(l.slice_bytes * (desc.depth_or_array_size as u64).max(1))
}

/// Element extent of one GFX10 4 KiB *thick* (3D) block for `bpe`-byte elements. A 1 KiB 3D
/// micro-block holds `1024 / bpe` elements (16x8x8 at 1 B down to 4x4x4 at 16 B); a 4 KiB block
/// doubles its height and depth.
pub fn thick_4kb_block(bpe: u32) -> Option<(u32, u32, u32)> {
    let (w, h, d) = match bpe {
        1 => (16, 8, 8),
        2 => (8, 8, 8),
        4 => (8, 8, 4),
        8 => (8, 4, 4),
        16 => (4, 4, 4),
        _ => return None,
    };
    Some((w, h * 2, d * 2))
}

/// Bytes of a one-mip 3D texture in 4 KiB thick blocks (layout `0x105` on a volume): whole
/// blocks in x, y and z. Measured (phase 2G record `0x92`, phase 3A-1): a 256x32x8 DXGI 54
/// (2-byte) volume occupies 0x40000 bytes in the title's file = 32 x 2 x 1 blocks of 8x16x16.
pub fn gfx10_volume_4kb_bytes(desc: &ResourceDesc) -> Option<u64> {
    if desc.dimension != RESOURCE_DIMENSION_TEXTURE3D || desc.sample_desc.count > 1 || mip_count(desc) != 1 {
        return None;
    }
    let (bpe, block) = format_block_info(desc.format);
    let (bw, bh, bd) = thick_4kb_block(bpe)?;
    let (w, h) = crate::gfx10_tiling::element_extent(desc.width, desc.height, block);
    let d = (desc.depth_or_array_size as u32).max(1);
    Some(w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * d.div_ceil(bd) as u64 * SMALL_RESOURCE_PLACEMENT_ALIGNMENT)
}

/// The console answer for the descs [`allocation_info`] sizes as GFX10 surfaces, `None` for
/// the rest (buffers, MSAA, 1D, multi-mip 3D, render and depth targets, linear and 256 B
/// layouts).
pub fn console_texture_allocation(desc: &ResourceDesc) -> Option<ResourceAllocationInfo> {
    use crate::gfx10_tiling::SwMode;
    if desc.flags & (RESOURCE_FLAG_ALLOW_RENDER_TARGET | RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
        return None;
    }
    let asks_4k = desc.alignment == SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
        if desc.layout != 0x105 {
            return None;
        }
        let bytes = gfx10_volume_4kb_bytes(desc)?;
        let alignment = if asks_4k { SMALL_RESOURCE_PLACEMENT_ALIGNMENT } else { RESOURCE_PLACEMENT_ALIGNMENT };
        return Some(ResourceAllocationInfo { size_in_bytes: align_up(bytes, alignment), alignment });
    }
    let mode = match desc.layout {
        0 if asks_4k && small_4kb_eligible(desc) => SwMode::S4KS,
        0 => SwMode::S64KD,
        0x105 => SwMode::S4KS,
        l if crate::services::is_64kb_tiled_layout(l) => SwMode::S64KD,
        _ => return None,
    };
    let bytes = gfx10_texture_bytes(desc, mode)?;
    let alignment = if mode == SwMode::S4KS && asks_4k { SMALL_RESOURCE_PLACEMENT_ALIGNMENT } else { RESOURCE_PLACEMENT_ALIGNMENT };
    Some(ResourceAllocationInfo { size_in_bytes: align_up(bytes.max(1), alignment), alignment })
}

/// The pre-2G answer: the linear footprint (256-byte pitch), whole tiles for 64 KiB layouts,
/// the caller's alignment when it is a power of two.
pub fn allocation_info_linear(desc: &ResourceDesc) -> ResourceAllocationInfo {
    let msaa = desc.sample_desc.count > 1;
    let mut alignment = if desc.alignment != 0 {
        desc.alignment
    } else if msaa {
        MSAA_PLACEMENT_ALIGNMENT
    } else {
        RESOURCE_PLACEMENT_ALIGNMENT
    };
    if !alignment.is_power_of_two() {
        alignment = RESOURCE_PLACEMENT_ALIGNMENT;
    }
    let raw = if desc.dimension == RESOURCE_DIMENSION_BUFFER {
        desc.width
    } else {
        let (_, total) = copyable_footprints(desc, 0, subresource_count(desc), 0);
        // A 64 KiB-swizzled texture occupies whole tiles (the title writes subresources at
        // their tile offsets), which can exceed the linear footprint.
        (total * desc.sample_desc.count.max(1) as u64).max(crate::services::tiled_allocation_bytes(desc).unwrap_or(0))
    };
    ResourceAllocationInfo { size_in_bytes: align_up(raw.max(1), alignment), alignment }
}

/// Bytes Hamlet backs a resource with: the console size, and never less than the linear
/// footprint (a layout-`0` texture is still read through the linear plan).
pub fn backing_bytes(desc: &ResourceDesc) -> u64 {
    allocation_info(desc).size_in_bytes.max(allocation_info_linear(desc).size_in_bytes)
}

// ---------------------------------------------------------------------------------------------
// States
// ---------------------------------------------------------------------------------------------

/// `D3D12_HEAP_TYPE_DEFAULT`.
const HEAP_TYPE_DEFAULT: u32 = 1;
/// `D3D12_HEAP_TYPE_READBACK`.
const HEAP_TYPE_READBACK: u32 = 3;
/// `D3D12_HEAP_TYPE_CUSTOM`.
const HEAP_TYPE_CUSTOM: u32 = 4;
/// `D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE`.
const CPU_PAGE_PROPERTY_NOT_AVAILABLE: u32 = 1;
/// `D3D12_CPU_PAGE_PROPERTY_WRITE_BACK`.
const CPU_PAGE_PROPERTY_WRITE_BACK: u32 = 3;
/// `D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES`:
/// guaranteed buffer-only heap (never CPU-read by `texsrc`).
const HEAP_FLAG_BUFFER_ONLY_MASK: u32 = 0x40 | 0x80;

/// `true` when `props` denotes a GPU-only (`DEFAULT` or `CUSTOM` with `CPU_PAGE_PROPERTY_NOT_AVAILABLE`)
/// heap suitable for ReBAR `DEVICE_LOCAL` buffer backing. Excludes `UPLOAD`, `READBACK`, and
/// CPU-readable custom heaps.
#[inline]
pub(crate) fn is_gpu_only_buffer_heap(props: &HeapProperties) -> bool {
    props.heap_type == HEAP_TYPE_DEFAULT
        || (props.heap_type == HEAP_TYPE_CUSTOM && props.cpu_page_property == CPU_PAGE_PROPERTY_NOT_AVAILABLE)
}

/// Host or ReBAR `DEVICE_LOCAL` VRAM backing for committed resources and `ID3D12Heap`s.
pub enum HeapMem {
    Host(HostAlloc),
    Rebar(hamlet_vk::host_mem::RebarAlloc),
}

impl HeapMem {
    pub fn ptr(&self) -> *mut u8 {
        match self {
            HeapMem::Host(a) => a.ptr(),
            HeapMem::Rebar(a) => a.ptr(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            HeapMem::Host(a) => a.len(),
            HeapMem::Rebar(a) => a.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub enum Backing {
    Owned(HeapMem),
    /// Aliases a heap allocation; holds one reference on `heap`.
    Placed { heap: *mut c_void, ptr: *mut u8, len: usize },
    /// Aliases a caller-supplied GPU/host virtual address (`CreatePlacedResourceX`).
    PlacedExternal { ptr: *mut u8, len: usize },
    Reserved,
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            unsafe { proxy::com_release(heap) };
        }
    }
}

impl Backing {
    pub fn cpu(&self) -> Option<(*mut u8, usize)> {
        match self {
            Backing::Owned(a) => Some((a.ptr(), a.len())),
            Backing::Placed { ptr, len, .. } => Some((*ptr, *len)),
            Backing::PlacedExternal { ptr, len } => Some((*ptr, *len)),
            Backing::Reserved => None,
        }
    }
}

pub struct ResourceState {
    pub desc: ResourceDesc1,
    pub heap_props: HeapProperties,
    pub heap_flags: u32,
    pub initial_state: u32,
    pub backing: Backing,
    pub gpu_va: u64,
    pub size: u64,
    pub map_count: AtomicU32,
}

pub struct HeapState {
    pub desc: HeapDesc,
    pub mem: HeapMem,
}

pub struct DescriptorHeapState {
    pub desc: DescriptorHeapDesc,
    pub increment: u32,
    pub mem: HostAlloc,
}

pub struct FenceState {
    pub value: AtomicU64,
    pub flags: u32,
    pending: Mutex<Vec<(u64, usize)>>,
}

impl FenceState {
    pub fn new(initial: u64, flags: u32) -> Self {
        Self { value: AtomicU64::new(initial), flags, pending: Mutex::new(Vec::new()) }
    }

    /// Set the completed value and fire every pending event it satisfies.
    pub fn signal(&self, v: u64) {
        self.value.store(v, Ordering::Release);
        let mut p = self.pending.lock().unwrap();
        p.retain(|&(target, h)| {
            if v >= target {
                sys::set_event(h as *mut c_void);
                false
            } else {
                true
            }
        });
    }

    /// Returns `true` if the event was signalled immediately.
    pub fn set_event_on_completion(&self, target: u64, h: *mut c_void) -> bool {
        let mut p = self.pending.lock().unwrap();
        if self.value.load(Ordering::Acquire) >= target {
            sys::set_event(h);
            true
        } else {
            if !h.is_null() {
                p.push((target, h as usize));
            }
            false
        }
    }

    pub fn pending_events(&self) -> usize {
        self.pending.lock().unwrap().len()
    }
}

/// Verified Xbox Series X|S descriptor increments: CBV/SRV/UAV 32, Sampler 16, RTV 112, DSV 128.
pub fn descriptor_increment(heap_type: u32) -> u32 {
    match heap_type {
        DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => 32,
        DESCRIPTOR_HEAP_TYPE_SAMPLER => 16,
        DESCRIPTOR_HEAP_TYPE_RTV => 112,
        DESCRIPTOR_HEAP_TYPE_DSV => 128,
        _ => 32,
    }
}

// ---------------------------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------------------------

pub enum ResourcePlacement {
    Committed,
    Placed { heap: *mut c_void, offset: u64 },
    PlacedAtAddress { gpu_va: u64 },
    Reserved,
}

impl D3D12XRuntime {
    /// Try sub-allocating a GPU-only buffer or buffer-only heap from the ReBAR `DEVICE_LOCAL`
    /// slab pool, refreshing `self.gpu`'s known ReBAR slab list whenever a new slab is opened.
    fn alloc_rebar_mem(&self, size: usize, align: usize) -> Option<hamlet_vk::host_mem::RebarAlloc> {
        let pool = self.rebar_pool.as_ref()?;
        if !pool.is_enabled() {
            return None;
        }
        let ra = pool.alloc(size, align)?;
        let va = ra.ptr() as u64;
        if !self.gpu.is_rebar_addr(va) {
            let slabs: Vec<(u64, u64)> = pool.slabs_snapshot().into_iter().map(|s| (s.host_base, s.size)).collect();
            self.gpu.set_rebar_slabs(&slabs);
        }
        Some(ra)
    }

    pub(crate) fn create_resource_proxy(
        &self,
        device: *mut c_void,
        desc: ResourceDesc1,
        heap_props: HeapProperties,
        heap_flags: u32,
        initial_state: u32,
        placement: ResourcePlacement,
    ) -> Result<*mut c_void, HResult> {
        // Placed buffers (`CreatePlacedResourceX` / `CreatePlacedResource`) may be packed at
        // sub-64 KiB granularity inside a title pool or heap; rounding `desc.width` up to 64 KiB
        // would over-claim the start of the immediately following placed buffer in `register_range`.
        let size = match (&placement, desc.dimension) {
            (ResourcePlacement::Placed { .. } | ResourcePlacement::PlacedAtAddress { .. }, RESOURCE_DIMENSION_BUFFER) => {
                desc.width.max(1)
            }
            _ => backing_bytes(&desc.base()),
        };
        let (backing, gpu_va) = match placement {
            ResourcePlacement::Committed => {
                if desc.dimension == RESOURCE_DIMENSION_BUFFER && is_gpu_only_buffer_heap(&heap_props) {
                    // D3D12 committed buffers guarantee 64 KiB GPU VA alignment (matching
                    // `HostAlloc::new_pooled` and 64 KiB guest page granularity).
                    if let Some(ra) = self.alloc_rebar_mem(size as usize, 65_536) {
                        let va = ra.ptr() as u64;
                        (Backing::Owned(HeapMem::Rebar(ra)), va)
                    } else {
                        let a = HostAlloc::new_pooled(size as usize).ok_or(E_OUTOFMEMORY)?;
                        let va = a.ptr() as u64;
                        (Backing::Owned(HeapMem::Host(a)), va)
                    }
                } else {
                    let a = HostAlloc::new_pooled(size as usize).ok_or(E_OUTOFMEMORY)?;
                    let va = a.ptr() as u64;
                    (Backing::Owned(HeapMem::Host(a)), va)
                }
            }
            ResourcePlacement::Placed { heap, offset } => {
                let h = self.proxy_of(heap, iface::HEAP).ok_or(E_INVALIDARG)?;
                let ProxyState::Heap(ref hs) = h.state else { return Err(E_INVALIDARG) };
                if offset >= hs.mem.len() as u64 {
                    return Err(E_INVALIDARG);
                }
                let ptr = unsafe { hs.mem.ptr().add(offset as usize) };
                let len = (hs.mem.len() as u64 - offset) as usize;
                unsafe { proxy::com_add_ref(heap) };
                (Backing::Placed { heap, ptr, len }, ptr as u64)
            }
            ResourcePlacement::PlacedAtAddress { gpu_va } => {
                if gpu_va >= proxy::MIN_PLAUSIBLE_PTR as u64 {
                    (Backing::PlacedExternal { ptr: gpu_va as *mut u8, len: size as usize }, gpu_va)
                } else {
                    let a = HostAlloc::new_pooled(size as usize).ok_or(E_OUTOFMEMORY)?;
                    let va = a.ptr() as u64;
                    (Backing::Owned(HeapMem::Host(a)), va)
                }
            }
            ResourcePlacement::Reserved => (Backing::Reserved, self.reg.alloc_reserved_va(size)),
        };
        let host_backed = backing.cpu().is_some();
        if host_backed {
            self.gpu.register_range(gpu_va, size);
            if desc.dimension == RESOURCE_DIMENSION_BUFFER
                && matches!(placement, ResourcePlacement::Placed { .. } | ResourcePlacement::PlacedAtAddress { .. })
            {
                self.gpu.check_placed_buffer_high_window_crossing(gpu_va, size);
            }
            // Coherent BVH-in-VRAM: if a non-BVH placed resource reuses a host address range that
            // had mirrored BVH pages, detach those VRAM slots and restore host BDAs in stream order
            // so subsequent CPU writes and GPU reads/copies stay coherent on host RAM.
            // Skip for `D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE` (`0x400000`) so
            // placing a second BVH on the same 64 KiB page does not evict its neighbor BVH.
            const STATE_RT_AS: u32 = 0x400000;
            if initial_state != STATE_RT_AS
                && matches!(placement, ResourcePlacement::Placed { .. } | ResourcePlacement::PlacedAtAddress { .. })
            {
                let mirror = self.presentation.vram_mirror.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some(pool) = mirror {
                    let detached = if !pool.is_enabled() {
                        pool.invalidate_host_range(gpu_va, size)
                    } else if size > 0 && gpu_va >= 0x10000 {
                        // Under unified mirroring (`pool.is_enabled()`), trackable pages (Tier 1
                        // `MEM_WRITE_WATCH` or Tier 2/3 physical pool pages) stay coherent
                        // automatically; detach any stale BVH mirror page whose backing is NOT
                        // trackable so non-RT-AS placed reuse on untracked memory cannot retain
                        // stale BVH bytes.
                        const P: u64 = hamlet_vk::page_table::GUEST_PAGE_SIZE;
                        let first_hp = gpu_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                        let last_hp = (gpu_va.saturating_add(size - 1) >> hamlet_vk::page_table::GUEST_PAGE_SHIFT)
                            .min(first_hp.saturating_add(4095));
                        let mut out = Vec::new();
                        let mut run_start: Option<u64> = None;
                        let mut run_pages: u64 = 0;
                        for hp in first_hp..=last_hp {
                            let page_va = hp << hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                            let trackable = crate::mirror_sync::is_pool_host_va(page_va)
                                || crate::sys::is_write_watched(page_va as usize);
                            if !trackable {
                                match run_start {
                                    Some(s) if s + run_pages == hp => run_pages += 1,
                                    Some(s) => {
                                        out.extend(pool.invalidate_host_range(
                                            s << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                                            run_pages * P,
                                        ));
                                        run_start = Some(hp);
                                        run_pages = 1;
                                    }
                                    None => {
                                        run_start = Some(hp);
                                        run_pages = 1;
                                    }
                                }
                            }
                        }
                        if let Some(s) = run_start {
                            out.extend(pool.invalidate_host_range(
                                s << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                                run_pages * P,
                            ));
                        }
                        out
                    } else {
                        Vec::new()
                    };
                    if !detached.is_empty() {
                        let remaps: Vec<hamlet_vk::GuestPageRemap> = detached
                            .into_iter()
                            .map(|(gp, hp)| hamlet_vk::GuestPageRemap {
                                dst_page: gp,
                                src_page: 0,
                                count: 1,
                                constant: false,
                                src_host: hp << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                            })
                            .collect();
                        self.submit_recorded(&[hamlet_vk::RecordedCmd::RemapGuestPages { remaps, no_hazard: false }]);
                    }
                }
            }
            if desc.dimension == RESOURCE_DIMENSION_BUFFER && initial_state != STATE_RT_AS {
                // GPU-writable (`ALLOW_UNORDERED_ACCESS`) and CPU-readback (`READBACK`, Write-Back
                // `CUSTOM`) buffers are `gpu_write_excluded`: descriptor-table UAV writes are never
                // tracked at execution time, so these pages stay on coherent `VkHostMemory` (or a
                // `HOST_CACHED` Spill Slab under hardware sparse VA) instead of ReBAR.
                let is_gpu_writable_or_readback = heap_props.heap_type == HEAP_TYPE_READBACK
                    || (heap_props.heap_type == HEAP_TYPE_CUSTOM
                        && heap_props.cpu_page_property == CPU_PAGE_PROPERTY_WRITE_BACK)
                    || (desc.flags & RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
                if is_gpu_writable_or_readback {
                    self.gpu.note_gpu_writable_range(gpu_va, size);
                } else {
                    // Use `explicit_buffer = false` at creation time so a buffer placed over a
                    // registered texture does not prematurely override image exclusion; genuine
                    // CBV/SRV/VB/IB/indirect bindings promote with `explicit_buffer = true`.
                    self.gpu.note_buffer_mirror_range(gpu_va, size, false);
                }
            }
        }
        let is_texture = desc.dimension != RESOURCE_DIMENSION_BUFFER;
        let st = ResourceState {
            desc,
            heap_props,
            heap_flags,
            initial_state,
            backing,
            gpu_va,
            size,
            map_count: AtomicU32::new(0),
        };
        let p = self.new_proxy(iface::RESOURCE, "ID3D12Resource", RESOURCE_VTBL.as_ptr(), device, ProxyState::Resource(st));
        if host_backed && is_texture {
            self.gpu.register_texture(gpu_va, size, p as usize);
        }
        let is_gpu_target = (desc.dimension == RESOURCE_DIMENSION_TEXTURE2D
            && desc.flags
                & (RESOURCE_FLAG_ALLOW_RENDER_TARGET
                    | RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                    | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                != 0)
            || ((desc.dimension == RESOURCE_DIMENSION_TEXTURE3D || desc.dimension == RESOURCE_DIMENSION_TEXTURE1D)
                && desc.flags & RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != 0);
        if is_gpu_target {
            self.gpu.register_target_base(gpu_va, p as u64);
        }
        if is_texture {
            crate::services::diag_log(|| {
                format!("create res={:#x} va={gpu_va:#x} size={size:#x} {}", p as usize, crate::services::desc_text(&desc.base()))
            });
        }
        Ok(p)
    }

    pub(crate) fn create_heap_proxy(&self, device: *mut c_void, desc: HeapDesc) -> Result<*mut c_void, HResult> {
        let req_size = desc.size_in_bytes.max(1) as usize;
        let mem = if is_gpu_only_buffer_heap(&desc.properties)
            && (desc.flags & HEAP_FLAG_BUFFER_ONLY_MASK) == HEAP_FLAG_BUFFER_ONLY_MASK
        {
            let align = if desc.alignment.is_power_of_two() && desc.alignment >= RESOURCE_PLACEMENT_ALIGNMENT {
                desc.alignment as usize
            } else {
                RESOURCE_PLACEMENT_ALIGNMENT as usize
            };
            if let Some(ra) = self.alloc_rebar_mem(req_size, align) {
                HeapMem::Rebar(ra)
            } else {
                HeapMem::Host(HostAlloc::new_pooled(req_size).ok_or(E_OUTOFMEMORY)?)
            }
        } else {
            HeapMem::Host(HostAlloc::new_pooled(req_size).ok_or(E_OUTOFMEMORY)?)
        };
        self.gpu.register_range(mem.ptr() as u64, mem.len() as u64);
        Ok(self.new_proxy(iface::HEAP, "ID3D12Heap", HEAP_VTBL.as_ptr(), device, ProxyState::Heap(HeapState { desc, mem })))
    }

    pub(crate) fn create_descriptor_heap_proxy(
        &self,
        device: *mut c_void,
        desc: DescriptorHeapDesc,
    ) -> Result<*mut c_void, HResult> {
        let inc = descriptor_increment(desc.heap_type);
        let n = desc.num_descriptors.max(1) as usize;
        let mem = HostAlloc::new_pooled(n.checked_mul(inc as usize).ok_or(E_OUTOFMEMORY)?).ok_or(E_OUTOFMEMORY)?;
        self.reg.register_descriptor_range(mem.ptr() as usize, n * inc as usize);
        self.gpu.register_range(mem.ptr() as u64, mem.len() as u64);
        if let Some(t) = crate::trace::on() {
            t.heap(mem.ptr() as u64, &desc, inc);
        }
        Ok(self.new_proxy(
            iface::DESCRIPTOR_HEAP,
            "ID3D12DescriptorHeap",
            DESCRIPTOR_HEAP_VTBL.as_ptr(),
            device,
            ProxyState::DescriptorHeap(DescriptorHeapState { desc, increment: inc, mem }),
        ))
    }

    pub(crate) fn create_fence_proxy(&self, device: *mut c_void, initial: u64, flags: u32) -> *mut c_void {
        self.new_proxy(iface::FENCE, "ID3D12Fence", FENCE_VTBL.as_ptr(), device, ProxyState::Fence(FenceState::new(initial, flags)))
    }

    /// A real `ID3DBlob` holding `bytes`.
    pub fn create_blob(&self, bytes: Vec<u8>) -> *mut c_void {
        self.new_proxy(iface::BLOB, "ID3DBlob", BLOB_VTBL.as_ptr(), std::ptr::null_mut(), ProxyState::Blob(bytes))
    }

    /// Fence state behind a fence pointer the title passed in (if it is one of ours).
    pub(crate) fn fence_state<'a>(&self, p: *mut c_void) -> Option<&'a FenceState> {
        match self.proxy_of(p, iface::FENCE).map(|o| &o.state) {
            Some(ProxyState::Fence(f)) => Some(f),
            _ => None,
        }
    }

    pub(crate) fn resource_state<'a>(&self, p: *mut c_void) -> Option<&'a ResourceState> {
        match self.proxy_of(p, iface::RESOURCE).map(|o| &o.state) {
            Some(ProxyState::Resource(r)) => Some(r),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// ID3D12Resource (25 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(resource_unimpl_slot, resource_named_slot, iface::RESOURCE);

unsafe fn res<'a>(this: *mut c_void) -> &'a ResourceState {
    match unsafe { &obj(this).state } {
        ProxyState::Resource(r) => r,
        _ => unreachable!("resource vtable on non-resource"),
    }
}

unsafe extern "system" fn res_map(this: *mut c_void, sub: u32, _read: *const Range, pp: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "Map") };
    let r = unsafe { res(this) };
    let Some((base, len)) = r.backing.cpu() else {
        unsafe { proxy::null_out(pp) };
        return E_INVALIDARG;
    };
    r.map_count.fetch_add(1, Ordering::Relaxed);
    if !pp.is_null() {
        let off = if sub == 0 {
            0
        } else {
            let (fp, _) = copyable_footprints(&r.desc.base(), 0, sub + 1, 0);
            fp.last().map(|f| f.0.offset).unwrap_or(0)
        };
        unsafe { *pp = base.add((off as usize).min(len.saturating_sub(1))) as *mut c_void };
    }
    S_OK
}

unsafe extern "system" fn res_unmap(this: *mut c_void, _sub: u32, _written: *const Range) {
    unsafe { rec(this, "Unmap") };
    let r = unsafe { res(this) };
    // CPU writes through the mapping are done: textures over these bytes are re-checked.
    if let Some((base, len)) = r.backing.cpu() {
        unsafe { crate::proxy::rt(this) }.gpu.mark_sampled_dirty(base as u64, len as u64, "Unmap");
    }
    let mut cur = r.map_count.load(Ordering::Relaxed);
    while let Some(next) = cur.checked_sub(1) {
        match r.map_count.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

unsafe extern "system" fn res_get_desc(this: *mut c_void, out: *mut ResourceDesc) -> *mut ResourceDesc {
    unsafe {
        rec(this, "GetDesc");
        if !out.is_null() {
            *out = res(this).desc.base();
        }
    }
    out
}

/// Xbox `D3D12Resource2_Function_Table::GetDesc1`: free C function returning `ResourceDesc1` by value.
unsafe extern "system" fn res_get_desc1(this: *mut c_void) -> ResourceDesc1 {
    unsafe {
        rec(this, "GetDesc1");
        res(this).desc
    }
}

unsafe extern "system" fn res_get_gpu_va(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetGPUVirtualAddress");
        res(this).gpu_va
    }
}

/// `D3D12_BOX`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Box3 {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// Copy between a resource subresource and linear CPU memory. `to_resource` selects direction.
unsafe fn subresource_copy(
    r: &ResourceState,
    sub: u32,
    bx: *const Box3,
    cpu: *mut u8,
    cpu_row_pitch: u32,
    cpu_depth_pitch: u32,
    to_resource: bool,
) -> HResult {
    let Some((base, len)) = r.backing.cpu() else { return E_INVALIDARG };
    if cpu.is_null() {
        return E_INVALIDARG;
    }
    let (fp, _) = copyable_footprints(&r.desc.base(), 0, sub + 1, 0);
    let Some(&(placed, info)) = fp.last() else { return E_INVALIDARG };
    let f = placed.footprint;
    let b = if bx.is_null() {
        Box3 { left: 0, top: 0, front: 0, right: f.width, bottom: f.height, back: f.depth }
    } else {
        unsafe { *bx }
    };
    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
        return S_OK;
    }
    let bd = info.block_dim.max(1);
    let bpb = info.bytes_per_block as usize;
    let row_bytes = (b.right - b.left).div_ceil(bd) as usize * bpb;
    let rows = (b.bottom - b.top).div_ceil(bd) as usize;
    for z in 0..(b.back - b.front) as usize {
        for y in 0..rows {
            let res_off = placed.offset as usize
                + (b.front as usize + z) * f.row_pitch as usize * info.num_rows as usize
                + (b.top / bd) as usize * f.row_pitch as usize
                + y * f.row_pitch as usize
                + (b.left / bd) as usize * bpb;
            if res_off + row_bytes > len {
                return E_INVALIDARG;
            }
            let cpu_off = z * cpu_depth_pitch as usize + y * cpu_row_pitch as usize;
            unsafe {
                if to_resource {
                    std::ptr::copy(cpu.add(cpu_off), base.add(res_off), row_bytes);
                } else {
                    std::ptr::copy(base.add(res_off), cpu.add(cpu_off), row_bytes);
                }
            }
        }
    }
    S_OK
}

unsafe extern "system" fn res_write_to_subresource(
    this: *mut c_void,
    dst_sub: u32,
    dst_box: *const Box3,
    src: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> HResult {
    unsafe {
        rec(this, "WriteToSubresource");
        let r = res(this);
        let hr = subresource_copy(r, dst_sub, dst_box, src as *mut u8, src_row_pitch, src_depth_pitch, true);
        if let Some((base, len)) = r.backing.cpu() {
            crate::proxy::rt(this).gpu.mark_sampled_dirty(base as u64, len as u64, "WriteToSubresource");
            crate::pagetrack::record_range(base as u64, len as u64, crate::pagetrack::WriterKind::HostWrite);
        }
        hr
    }
}

unsafe extern "system" fn res_read_from_subresource(
    this: *mut c_void,
    dst: *mut c_void,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    src_sub: u32,
    src_box: *const Box3,
) -> HResult {
    unsafe {
        rec(this, "ReadFromSubresource");
        subresource_copy(res(this), src_sub, src_box, dst as *mut u8, dst_row_pitch, dst_depth_pitch, false)
    }
}

unsafe extern "system" fn res_get_heap_properties(this: *mut c_void, props: *mut HeapProperties, flags: *mut u32) -> HResult {
    unsafe {
        rec(this, "GetHeapProperties");
        let r = res(this);
        if matches!(r.backing, Backing::Reserved) {
            return E_INVALIDARG;
        }
        if !props.is_null() {
            *props = r.heap_props;
        }
        if !flags.is_null() {
            *flags = r.heap_flags;
        }
    }
    S_OK
}

/// Xbox `D3D12Resource_Function_Table::GetPlacementDescX` (slot 15): 56-byte struct by value.
unsafe extern "system" fn res_get_placement_desc_x(this: *mut c_void) -> ResourceDesc {
    unsafe {
        rec(this, "GetPlacementDescX");
        res(this).desc.base()
    }
}

pub static RESOURCE_VTBL: RawVtbl<25> = {
    let mut t = fallback_slots!(resource_unimpl_slot, 25);
    proxy::fill_device_child(&mut t);
    t[8] = res_map as *const ();
    t[9] = res_unmap as *const ();
    t[10] = res_get_desc as *const ();
    t[11] = res_get_gpu_va as *const ();
    t[12] = res_write_to_subresource as *const ();
    t[13] = res_read_from_subresource as *const ();
    t[14] = res_get_heap_properties as *const ();
    t[15] = res_get_placement_desc_x as *const ();
    t[19] = res_get_desc1 as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3D12Heap (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(heap_unimpl_slot, heap_named_slot, iface::HEAP);

unsafe extern "system" fn heap_get_desc(this: *mut c_void, out: *mut HeapDesc) -> *mut HeapDesc {
    unsafe {
        rec(this, "GetDesc");
        if let (false, ProxyState::Heap(h)) = (out.is_null(), &obj(this).state) {
            *out = h.desc;
        }
    }
    out
}

unsafe extern "system" fn heap_get_gpu_address_x(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetGpuAddressX");
        match &obj(this).state {
            ProxyState::Heap(h) => h.mem.ptr() as u64,
            _ => 0,
        }
    }
}

pub static HEAP_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(heap_unimpl_slot, 17);
    proxy::fill_device_child(&mut t);
    t[8] = heap_get_desc as *const ();
    t[10] = heap_get_gpu_address_x as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3D12DescriptorHeap (17 slots) — handle getters use the MSVC member sret ABI.
// ---------------------------------------------------------------------------------------------

define_fallback!(descriptor_heap_unimpl_slot, descriptor_heap_named_slot, iface::DESCRIPTOR_HEAP);

unsafe fn dheap<'a>(this: *mut c_void) -> &'a DescriptorHeapState {
    match unsafe { &obj(this).state } {
        ProxyState::DescriptorHeap(d) => d,
        _ => unreachable!("descriptor heap vtable on other object"),
    }
}

unsafe extern "system" fn dheap_get_desc(this: *mut c_void, out: *mut DescriptorHeapDesc) -> *mut DescriptorHeapDesc {
    unsafe {
        rec(this, "GetDesc");
        if !out.is_null() {
            *out = dheap(this).desc;
        }
    }
    out
}

/// Xbox `D3D12DescriptorHeap_Function_Table::GetCPUDescriptorHandleForHeapStart`:
/// free C function returning 8-byte `D3D12_CPU_DESCRIPTOR_HANDLE` directly in `RAX`.
unsafe extern "system" fn dheap_cpu_start(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetCPUDescriptorHandleForHeapStart");
        dheap(this).mem.ptr() as u64
    }
}

/// Xbox `D3D12DescriptorHeap_Function_Table::GetGPUDescriptorHandleForHeapStart`:
/// free C function returning 8-byte `D3D12_GPU_DESCRIPTOR_HANDLE` directly in `RAX`.
unsafe extern "system" fn dheap_gpu_start(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetGPUDescriptorHandleForHeapStart");
        dheap(this).mem.ptr() as u64
    }
}

pub static DESCRIPTOR_HEAP_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(descriptor_heap_unimpl_slot, 17);
    proxy::fill_device_child(&mut t);
    t[8] = dheap_get_desc as *const ();
    t[9] = dheap_cpu_start as *const ();
    t[10] = dheap_gpu_start as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3D12Fence / ID3D12Fence1 (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(fence_unimpl_slot, fence_named_slot, iface::FENCE);

unsafe fn fence<'a>(this: *mut c_void) -> &'a FenceState {
    match unsafe { &obj(this).state } {
        ProxyState::Fence(f) => f,
        _ => unreachable!("fence vtable on other object"),
    }
}

unsafe extern "system" fn fence_get_completed_value(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetCompletedValue");
        fence(this).value.load(Ordering::Acquire)
    }
}

unsafe extern "system" fn fence_set_event_on_completion(this: *mut c_void, value: u64, h: *mut c_void) -> HResult {
    unsafe {
        rec(this, "SetEventOnCompletion");
        let f = fence(this);
        if f.value.load(Ordering::Acquire) < value {
            crate::proxy::rt(this).presentation.signals.flush_open_for(this, value);
        }
        let fired = f.set_event_on_completion(value, h);
        if !fired && h.is_null() {
            // A held signal of this fence will complete once the GPU finishes its frame:
            // block for it (bounded, so a lost frame can never hang the title).
            let signals = &crate::proxy::rt(this).presentation.signals;
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while f.value.load(Ordering::Acquire) < value && signals.holds(this) && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            if f.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            // A null event means "block until reached". Nothing executes asynchronously here,
            // so blocking could never end; return immediately and record it.
            rec(this, "SetEventOnCompletion(null-event,unreached)");
        }
    }
    S_OK
}

unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> HResult {
    unsafe {
        rec(this, "Signal");
        let f = fence(this);
        if crate::cmd::wait64_trace_active() {
            let seq = crate::cmd::wait64_next_seq();
            let va = &f.value as *const AtomicU64 as u64;
            let prev = f.value.load(Ordering::Acquire);
            crate::cmd::wait64_log_line(&format!(
                "CPU_FENCE_SIGNAL seq={seq} f={} tid={:?} fence=0x{:x} va=0x{va:x} prev={prev} val={value}",
                crate::vk_bridge::present_count(),
                std::thread::current().id(),
                this as usize,
            ));
        }
        f.signal(value);
        crate::proxy::rt(this).on_cpu_fence_signal(this, value);
    }
    S_OK
}

unsafe extern "system" fn fence_get_creation_flags(this: *mut c_void) -> u32 {
    unsafe {
        rec(this, "GetCreationFlags");
        fence(this).flags
    }
}

unsafe extern "system" fn fence_get_gpu_address_x(this: *mut c_void) -> u64 {
    unsafe {
        rec(this, "GetGpuAddressX");
        let f = fence(this);
        let addr = &f.value as *const AtomicU64 as u64;
        // A 64-bit bottom-of-pipe write there is this fence's signal (`signals::queue_writes`).
        let is_new = crate::proxy::rt(this).presentation.fence_addrs.lock().unwrap().insert(addr, this as usize).is_none();
        if is_new && crate::cmd::wait64_trace_enabled() {
            eprintln!(
                "[hamlet-wait64] FENCE_GPU_ADDR fence=0x{:x} va=0x{addr:x} cur={}",
                this as usize,
                f.value.load(Ordering::Acquire),
            );
        }
        addr
    }
}

pub static FENCE_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(fence_unimpl_slot, 17);
    proxy::fill_device_child(&mut t);
    t[8] = fence_get_completed_value as *const ();
    t[9] = fence_set_event_on_completion as *const ();
    t[10] = fence_signal as *const ();
    t[11] = fence_get_creation_flags as *const ();
    t[12] = fence_get_gpu_address_x as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// ID3DBlob (6 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(blob_unimpl_slot, blob_named_slot, iface::BLOB);

unsafe extern "system" fn blob_get_buffer_pointer(this: *mut c_void) -> *mut c_void {
    unsafe {
        rec(this, "GetBufferPointer");
        match &obj(this).state {
            ProxyState::Blob(v) => v.as_ptr() as *mut c_void,
            _ => std::ptr::null_mut(),
        }
    }
}

unsafe extern "system" fn blob_get_buffer_size(this: *mut c_void) -> usize {
    unsafe {
        rec(this, "GetBufferSize");
        match &obj(this).state {
            ProxyState::Blob(v) => v.len(),
            _ => 0,
        }
    }
}

pub static BLOB_VTBL: RawVtbl<6> = {
    let mut t = fallback_slots!(blob_unimpl_slot, 6);
    proxy::fill_unknown(&mut t);
    t[3] = blob_get_buffer_pointer as *const ();
    t[4] = blob_get_buffer_size as *const ();
    RawVtbl(t)
};
