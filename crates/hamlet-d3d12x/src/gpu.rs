//! GPU-facing frontend state shared by the device, command lists and the Vulkan bridge:
//!
//! * **Guest memory** ([`GpuMemory`]): every GPU-visible host range (buffer resources, heaps,
//!   descriptor heaps, the vertex-buffer-block slab) is registered at creation. Any address
//!   the title hands the GPU through D3D12 (`CreateConstantBufferView`,
//!   `CreatePlacedRawShaderResourceViewX`, `IASetVertexBuffers`, root descriptor tables and
//!   root CBV/SRV/UAVs) is rewritten into a guest alias below 4 GiB
//!   ([`hamlet_vk::GuestAliasSpace`]), so 32-bit table handles, 40-bit vertex-buffer-block
//!   pointers and 48-bit buffer bases all resolve through the presenter's 512 KiB page table
//!   (`m5_intro_draw_spec.md` sections 6 and 8). An address outside every registered range
//!   becomes 0, which reads the page table's zero page.
//! * **Root signatures** ([`RootLayout`]): the parameter list is kept in Hamlet's blob and
//!   packed into user SGPRs from s8 (table 1 dword, root CBV/SRV/UAV 2, constants N).
//! * **Native shaders** ([`NativeProgram`], [`compile_native_pair`]): raw RDNA 2 VS/PS code
//!   compiled once per `(vs hash, ps hash)` with `hamlet-spv`.
//! * **Descriptor encodings** ([`cbv_slot`], [`buffer_slot`], [`vb_entry`]): the native
//!   GFX10 slot bytes of section 7.4.

use crate::sys::HostAlloc;
pub use crate::native_compile::{
    ComputeRegs, ComputeSpirv, NGG_DEFAULT_RSRC, NGG_LDS_BYTES, ProgramSpirv, USER_SGPRS, compile_native_compute, compile_native_mesh_at, compile_native_pair,
    compile_native_pair_at,
};
use hamlet_vk::{AliasRegion, BlendState, GraphicsState, GuestAliasSpace, RenderTargetDesc, StencilFace, VertexBufferView};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Vertex-buffer slots per block (`D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`).
pub const VB_SLOTS: usize = 32;
/// One block: 32 native 16-byte vertex-buffer descriptors.
pub const VB_BLOCK_BYTES: u64 = (VB_SLOTS * 16) as u64;
/// Ring of vertex-buffer blocks (65,536 blocks before reuse).
pub const VB_SLAB_BYTES: usize = 32 << 20;
/// Largest committed title-memory run [`GpuMemory::guest_va`] adopts in one go.
pub const MAX_ADOPTED_BYTES: usize = 256 << 20;
// Phase M7-V2 (ADR 0002): every adopted run — including a 2-chunk widened straddle adoption
// (`committed_rw_run_covering` up to `2 * MAX_ADOPTED_BYTES`) — must stay strictly below one
// 2 GiB Sparse VA Chunk and fit comfortably inside low-space chunk 1's usable capacity.
const _: () = assert!(
    (MAX_ADOPTED_BYTES as u64) <= (256u64 << 20)
        && (2 * (MAX_ADOPTED_BYTES as u64)) < hamlet_vk::page_table::SPARSE_CHUNK_BYTES
        && (2 * (MAX_ADOPTED_BYTES as u64))
            <= ((hamlet_vk::page_table::HIGH_GUARD_FIRST - hamlet_vk::page_table::CHUNK_PAGES) as u64)
                << hamlet_vk::page_table::GUEST_PAGE_SHIFT
);

/// Clip a probed committed title-memory run `[raw_base .. raw_end)` against existing adopted
/// regions so normal adoptions stay disjoint while a full-span or 256 MiB boundary-straddling
/// request `[host .. host + span)` (e.g. `bvh_blas_dest`) still receives a contiguous 64 KiB-
/// aligned span covering the entire request (bounded strictly below one `2 GiB` sparse chunk).
fn clip_adopted_run(
    raw_base: u64,
    raw_end: u64,
    host: u64,
    span: u64,
    require_full_span: bool,
    existing_adopted: &[(u64, u64)],
) -> Option<(u64, u64)> {
    if raw_base > host || raw_end <= host {
        return None;
    }
    let req_span = span.max(1);
    let need_end = host.checked_add(req_span);
    if require_full_span {
        let e = need_end?;
        if raw_end < e {
            return None;
        }
    }
    let (mut base, mut end) = (raw_base, raw_end);
    let mut overlaps_existing_covering_host = false;
    for &(r_start, r_end) in existing_adopted {
        if r_end <= base || r_start >= end {
            continue;
        }
        if r_end <= host {
            let aligned = r_end.next_multiple_of(4096);
            base = base.max(if aligned <= host { aligned } else { r_end });
        } else if r_start > host {
            let aligned = r_start & !4095;
            end = end.min(if aligned > host { aligned } else { r_start });
        } else {
            overlaps_existing_covering_host = true;
        }
    }

    let straddles_256m = need_end.is_some_and(|e| {
        const GRID_MASK: u64 = !((MAX_ADOPTED_BYTES as u64) - 1);
        (host & GRID_MASK) != ((e - 1) & GRID_MASK)
    });
    let want_full = require_full_span
        || (straddles_256m
            && req_span <= MAX_ADOPTED_BYTES as u64
            && need_end.is_some_and(|e| raw_end >= e));
    if want_full
        && let Some(need_end) = need_end
        && (base > host || end < need_end || overlaps_existing_covering_host)
    {
        let page = hamlet_vk::page_table::GUEST_PAGE_SIZE;
        let bridge_base = (host & !(page - 1)).max(raw_base);
        let bridge_end = need_end
            .checked_next_multiple_of(page)
            .unwrap_or(raw_end)
            .min(raw_end);
        let max_span = (MAX_ADOPTED_BYTES as u64).saturating_add(page);
        if bridge_base <= host
            && bridge_end >= need_end
            && (bridge_end - bridge_base) <= max_span.max(req_span.min((2 * MAX_ADOPTED_BYTES) as u64))
            && (bridge_end - bridge_base) < hamlet_vk::page_table::SPARSE_CHUNK_BYTES
        {
            return Some((bridge_base, bridge_end));
        }
        if require_full_span {
            return None;
        }
    }

    if base > host || end <= host {
        return None;
    }
    if require_full_span
        && let Some(need_end) = need_end
        && end < need_end
    {
        return None;
    }
    if (end - base) > MAX_ADOPTED_BYTES as u64
        && let Some(need_end) = need_end
        && end >= need_end
    {
        let page = hamlet_vk::page_table::GUEST_PAGE_SIZE;
        let shifted = (end.saturating_sub(MAX_ADOPTED_BYTES as u64) & !(page - 1)).max(base);
        if shifted <= host {
            base = shifted;
        }
    }
    Some((base, end))
}
/// First user SGPR holding root data (both stages, section 6).
pub const ROOT_SGPR_BASE: u32 = 8;
/// Native CBV qword 0 stride field (16 bytes) and qword 1 format word (section 7.4).
pub const CBV_STRIDE_FIELD: u64 = 16 << 48;
pub const CBV_FORMAT_WORD: u64 = 0x0002_403C << 32;

/// FNV-1a 64 of a code blob (the hash the shader captures use).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Free frontend indices below which stale placed views are released (m6 p3h: with nothing
/// capped, a run created about 100 new placed texture views per second in 3D, 46,000 keys in
/// 300 s, and none was ever released).
pub const EVICT_RESERVE: u32 = 4096;
/// Views released per batch.
pub const EVICT_BATCH: usize = 2048;
/// A view not created again for this many presents may be released.
pub const EVICT_IDLE_PRESENTS: u64 = 600;
/// Presents between idle-eviction passes at any index pressure (m6 p3la).
pub const EVICT_SCAN_PRESENTS: u64 = 120;

/// Frontend bindless texture indices: one per live texture key, freed indices first.
#[derive(Default)]
struct TextureIndices {
    by_key: HashMap<u64, u32>,
    free: Vec<u32>,
    /// Indices ever taken from the top of the range.
    high_water: u32,
    recycled: u64,
    /// m6 p3j: indices of UAV-capable images in `[FRONTEND_TEXTURE_INDEX_BASE,
    /// UAV_INDEX_END)`, used as their storage slot *and* their sampled index ([`UAV_INDEX_END`]).
    uav_by_key: HashMap<u64, u32>,
    uav_free: Vec<u32>,
    uav_high_water: u32,
}

/// End of the UAV index range (m6 p3j / p3m2). The compiled shaders read an image through a
/// UAV descriptor (`image_load`) from the *sampled* array at the descriptor's index, write it
/// (`image_store` / 32-bit `image_atomic_*`) to the *storage* array at the same index, and run
/// 64-bit `image_atomic_*` against its `R64_UINT` twin at `index + ATOMIC64_STORAGE_OFFSET`.
pub const UAV_INDEX_END: u32 = hamlet_vk::textures::ATOMIC64_STORAGE_OFFSET;

// ---------------------------------------------------------------------------------------------
// Slot encodings (section 7.4)
// ---------------------------------------------------------------------------------------------

/// Native constant-buffer view (first 16 bytes of a 32-byte slot).
pub fn cbv_slot(guest_va: u64, size_in_bytes: u64) -> [u64; 2] {
    [(guest_va & 0x0000_FFFF_FFFF_FFFF) | CBV_STRIDE_FIELD, (size_in_bytes.div_ceil(16) & 0xFFFF_FFFF) | CBV_FORMAT_WORD]
}

/// Native buffer view: base | stride << 48, element (or byte, stride 0) count in dword 2.
pub fn buffer_slot(guest_base: u64, stride: u32, num_records: u32) -> [u64; 2] {
    [(guest_base & 0x0000_FFFF_FFFF_FFFF) | ((stride as u64 & 0x3FFF) << 48), num_records as u64]
}

/// One native vertex-buffer descriptor of a block (`BufferLocation | Stride << 48`,
/// `SizeInBytes / Stride`). An empty or strideless view is all zero.
pub fn vb_entry(guest_va: u64, v: &VertexBufferView) -> [u64; 2] {
    if guest_va == 0 || v.stride_in_bytes == 0 {
        return [0, 0];
    }
    buffer_slot(guest_va, v.stride_in_bytes, v.size_in_bytes / v.stride_in_bytes)
}

// ---------------------------------------------------------------------------------------------
// Root signatures
// ---------------------------------------------------------------------------------------------

/// `D3D12_ROOT_PARAMETER_TYPE`.
pub const ROOT_PARAM_TABLE: u32 = 0;
pub const ROOT_PARAM_CONSTANTS: u32 = 1;
pub const ROOT_PARAM_CBV: u32 = 2;
pub const ROOT_PARAM_SRV: u32 = 3;
pub const ROOT_PARAM_UAV: u32 = 4;

/// One root parameter's place in the user SGPRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub kind: u32,
    pub dwords: u32,
    /// First SGPR (`ROOT_SGPR_BASE + sum of earlier sizes`).
    pub first_sgpr: u32,
    pub shader_register: u32,
    pub register_space: u32,
    pub visibility: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RootLayout {
    pub params: Vec<RootParam>,
    pub flags: u32,
}

impl RootLayout {
    /// Pack `(kind, num_32bit_values, register, space, visibility)` tuples in parameter
    /// order from s8. Measured for single-parameter signatures only (section 4).
    pub fn from_params(params: &[(u32, u32, u32, u32, u32)], flags: u32) -> Self {
        let mut sgpr = ROOT_SGPR_BASE;
        let params = params
            .iter()
            .map(|&(kind, n, reg, space, vis)| {
                let dwords = match kind {
                    ROOT_PARAM_TABLE => 1,
                    ROOT_PARAM_CONSTANTS => n,
                    _ => 2,
                };
                let p = RootParam { kind, dwords, first_sgpr: sgpr, shader_register: reg, register_space: space, visibility: vis };
                sgpr += dwords;
                p
            })
            .collect();
        Self { params, flags }
    }

    /// `(param index -> (first SGPR, dwords))`.
    pub fn param_sgpr_offsets(&self) -> Vec<(u32, u32)> {
        self.params.iter().map(|p| (p.first_sgpr, p.dwords)).collect()
    }

    pub fn total_dwords(&self) -> u32 {
        self.params.iter().map(|p| p.dwords).sum()
    }
}

/// Magic of Hamlet's root-signature blob; version 2 appends the parameter list.
pub const ROOT_BLOB_MAGIC: &[u8; 8] = b"HMLTRS01";
/// Bytes of one serialized parameter record (`kind, values, register, space, visibility`).
pub const ROOT_BLOB_PARAM_BYTES: usize = 20;
const ROOT_BLOB_HEADER_BYTES: usize = 24;

/// Serialize Hamlet's root-signature blob: `magic, version, num_params, num_samplers, flags`
/// then one 20-byte record per parameter.
pub fn root_blob(version: u32, num_samplers: u32, flags: u32, params: &[(u32, u32, u32, u32, u32)]) -> Vec<u8> {
    let mut v = ROOT_BLOB_MAGIC.to_vec();
    for x in [version, params.len() as u32, num_samplers, flags] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    for &(a, b, c, d, e) in params {
        for x in [a, b, c, d, e] {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    v
}

/// Parse a blob written by [`root_blob`] (`None` for anything else, e.g. a real `RTS0` blob
/// or a header-only blob).
pub fn parse_root_blob(bytes: &[u8]) -> Option<RootLayout> {
    if bytes.len() < ROOT_BLOB_HEADER_BYTES || &bytes[..8] != ROOT_BLOB_MAGIC {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let np = u(12) as usize;
    let flags = u(20);
    if np > 64 || bytes.len() < ROOT_BLOB_HEADER_BYTES + np * ROOT_BLOB_PARAM_BYTES {
        return None;
    }
    let params: Vec<_> = (0..np)
        .map(|i| {
            let o = ROOT_BLOB_HEADER_BYTES + i * ROOT_BLOB_PARAM_BYTES;
            (u(o), u(o + 4), u(o + 8), u(o + 12), u(o + 16))
        })
        .collect();
    Some(RootLayout::from_params(&params, flags))
}

/// Read the parameter list of a `D3D12_ROOT_SIGNATURE_DESC` / `_DESC1` / `_DESC2`
/// (`D3D12_ROOT_PARAMETER[1]`: type @0, union @8, visibility @24; 32 bytes each).
///
/// # Safety
/// `p_parameters` must be null or readable for `n` parameters.
pub unsafe fn read_root_params(p_parameters: *const u8, n: u32) -> Vec<(u32, u32, u32, u32, u32)> {
    if p_parameters.is_null() || n == 0 {
        return Vec::new();
    }
    let Some(bytes) = crate::sys::try_read(p_parameters as usize, n.min(64) as usize * 32) else {
        return Vec::new();
    };
    bytes
        .chunks_exact(32)
        .map(|p| {
            let u = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
            let kind = u(0);
            let vis = u(24);
            match kind {
                // DescriptorTable { NumDescriptorRanges, pDescriptorRanges }
                ROOT_PARAM_TABLE => (kind, u(8), 0, 0, vis),
                // Constants { ShaderRegister, RegisterSpace, Num32BitValues }
                ROOT_PARAM_CONSTANTS => (kind, u(16), u(8), u(12), vis),
                // Descriptor { ShaderRegister, RegisterSpace [, Flags] }
                _ => (kind, 2, u(8), u(12), vis),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Guest memory
// ---------------------------------------------------------------------------------------------

/// Result of resolving a host VA for ReBAR BVH VRAM mirroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhMirrorLookup {
    Ready { gva: u64, watched: bool },
    NoAlias,
    GuardPage,
}

/// Registry of GPU-visible host ranges plus the guest alias space (see the module docs).
pub struct GpuMemory {
    ranges: Mutex<BTreeMap<u64, u64>>,
    alias: RwLock<GuestAliasSpace>,
    /// Serializes the slow path of [`Self::guest_va_checked`] so concurrent threads never
    /// double-adopt or double-alias the same title memory run.
    adopt_lock: Mutex<()>,
    vb_slab: Option<HostAlloc>,
    vb_next: AtomicU64,
    /// Addresses that were outside every registered range (written as 0).
    pub unresolved: AtomicU64,
    /// Buffer / constant-buffer views of an unresolvable address, written as null descriptors
    /// (`num_records = 0`), and root views / descriptor tables pointed at the poison window
    /// ([`hamlet_vk::page_table::POISON_GUEST_VA`]) instead (m6 p3c spec §2.4 C1).
    pub null_views_unresolved: AtomicU64,
    /// Addresses resolved through a virtual region of the guest high window (m6 p3f).
    pub virtual_resolved: AtomicU64,
    /// High-window (`gva >= 4 GiB`, e.g. `virtual_only` reservations) buffer placements or buffer
    /// views whose guest VA range crossed a `2 GiB` **Sparse VA Chunk** boundary (Phase M7-V2).
    pub high_window_2gib_crossings: AtomicU64,
    /// Oversized vertex-buffer views clamped in [`Self::write_vb_block`] to their alias region.
    pub vb_clamped: AtomicU64,
    pub poison_roots_unresolved: AtomicU64,
    /// Title memory runs adopted as GPU-visible by [`GpuMemory::guest_va`].
    pub adopted: AtomicU64,
    /// The adopted runs themselves: `(base, len, host address that was asked for)`.
    adopted_runs: Mutex<Vec<(u64, u64, u64)>>,
    /// Frontend bindless texture indices by resource key.
    textures: Mutex<TextureIndices>,
    /// Targets whose image the presenter should create before the next frame.
    pending_targets: Mutex<Vec<RenderTargetDesc>>,
    /// Sampled (non-render-target) textures whose texels live in title memory, by key.
    sampled: Mutex<SampledTextures>,
    /// Placed views released under index pressure, waiting for the presenter to reset their
    /// slots before the indices are handed out again ([`Self::take_evicted`]).
    evicted: Mutex<Vec<(u64, u32)>>,
    /// Placed views released so far.
    pub evicted_total: AtomicU64,
    /// Frontend images freed because every page of their paged texture was unmapped (m6 p3la).
    pub unmapped_released: AtomicU64,
    /// `track_sampled` calls where an existing key was replaced with a different shape.
    pub shape_replaces: AtomicU64,
    /// Texture resources with host backing: `base VA -> (bytes, resource proxy)`.
    texture_ranges: Mutex<BTreeMap<u64, (u64, usize)>>,
    /// Storage (UAV) slots by resource key (1.., 0 = the presenter's default image).
    storage: Mutex<HashMap<u64, u32>>,
    /// UAV images the presenter should bind to storage slots before the next frame.
    pending_storage: Mutex<Vec<(RenderTargetDesc, u32)>>,
    /// Volume (3D UAV) images waiting for the presenter, and views of volumes handed out.
    pending_volumes: Mutex<Vec<hamlet_vk::VolumeDesc>>,
    pub volumes_queued: AtomicU64,
    /// UAV images whose format the presenter could not bind as storage.
    pub storage_failures: AtomicU64,
    /// Render-target and UAV resources by base VA (`base -> live resource keys`, newest last),
    /// so views that alias a target/UAV's memory resolve to its presenter image without
    /// collisions across transient placed-heap reuse.
    target_bases: Mutex<BTreeMap<u64, Vec<u64>>>,
    /// Extra bindless alias slots by `(target_key, alias_key)`.
    target_aliases: Mutex<HashMap<(u64, AliasSlotKey), u32>>,
    /// Active alias `(alias_key, slot, is_uav)` entries per `target_key` for clean retirement.
    aliases_by_target: Mutex<HashMap<u64, Vec<(AliasSlotKey, u32, bool)>>>,
    /// Alias views waiting for the presenter to create & bind.
    pending_aliases: Mutex<Vec<PendingTargetAlias>>,
    /// Retired alias slots waiting `FRAMES_IN_FLIGHT + 1` presents before bindless reset & reuse:
    /// `(slot, is_uav, retired_at_present)`.
    retired_aliases: Mutex<Vec<(u32, bool, u64)>>,
    /// m6 p3m4: sampled textures whose texels are GPU-written (block-compressed copy targets).
    /// Lock order: `sampled` before `bc`.
    bc: Mutex<BcState>,
    /// Guest-visible copies of native code that exists only decompressed (FSSM in XBCH),
    /// by code hash; `None` = the allocation failed (m6 prep K §4.2).
    code_copies: Mutex<HashMap<u64, Option<HostAlloc>>>,
    /// Host-mapped ranges of ReBAR `DEVICE_LOCAL` buffer slabs (`(host_base, size)`), kept out
    /// of [`Self::try_adopt_run`] so oversized views on ReBAR buffers never adopt Vulkan-mapped slabs.
    rebar_slabs: RwLock<Vec<(u64, u64)>>,
    /// `true` when the attached presenter has unified `VramMirrorPool` (`HAMLET_VRAM_MIRROR=1`) active.
    vram_mirror_active: std::sync::atomic::AtomicBool,
    /// `true` when the runtime & presenter have hardware sparse VA (`VkPageTable::is_sparse`) active.
    sparse_va_active: std::sync::atomic::AtomicBool,
    /// Lock-free direct-mapped tag cache of recently queued `(host_page_64k, explicit_buffer)`
    /// mirror promotions (`tag = (hp & 0x7FFF_FFFF_FFFF_FFFF) | ((explicit as u64) << 63)`),
    /// keeping the `5M+` CBV/SRV hot path strictly lock-free in steady state.
    mirror_seen_cache: Box<[AtomicU64]>,
    /// Deduplicated set of 64 KiB host pages already queued for mirror promotion (`hp -> explicit`).
    mirror_queued_pages: Mutex<HashMap<u64, bool>>,
    /// Pending `(raw_host_page_64k, explicit_buffer)` demand promotions drained by the presenter.
    pending_mirror_pages: Mutex<Vec<(u64, bool)>>,
    /// Pending `(host_va -> max_byte_len)` GPU buffer UAV write ranges recorded for the current
    /// frame, drained after frame submit to mark affected pages `VramGpuDirty`.
    pending_gpu_uav_writes: Mutex<HashMap<u64, u64>>,
    /// Pending `(guest_va -> max_byte_len)` GPU buffer UAV write ranges for high-window
    /// (`gpu_only_reservation_of`) virtual reservations, drained after frame submit.
    pending_gpu_uav_guest_writes: Mutex<HashMap<u64, u64>>,
    /// Pending `(host_va, byte_len, add)` image-exclusion updates for textures/RTs so
    /// `VramMirrorPool` skips duplicating `BindlessResources` / `RenderTargetPool` pages.
    pending_image_excludes: Mutex<Vec<(u64, u64, bool)>>,
    /// Lock-free direct-mapped tag cache of 64 KiB host pages already marked GPU-writable
    /// (UAV, Readback, CopyDst, QueryDst, CopyImageToBufferDst).
    gpu_writable_seen_cache: Box<[AtomicU64]>,
    /// Exact deduplicated set of 64 KiB host pages already queued for GPU-writable exclusion.
    gpu_writable_seen_pages: Mutex<HashSet<u64>>,
    /// Pending `(host_va, byte_len)` GPU-writable ranges drained by the presenter BEFORE
    /// `pending_mirror_promotions` and BEFORE `present_frame` so affected pages are excluded
    /// from ReBAR promotion and detached back to coherent `VkHostMemory` if already resident.
    pending_gpu_writable_excludes: Mutex<Vec<(u64, u64)>>,
    /// Pending `(guest_va -> max_byte_len)` GPU-writable exclusion ranges for high-window
    /// (`gpu_only_reservation_of`) virtual reservations drained by the presenter BEFORE
    /// `pending_mirror_promotions` and `present_frame`.
    pending_gpu_writable_guest_excludes: Mutex<HashMap<u64, u64>>,
}

/// A sampled BC texture the presenter owns (m6 p3m4).
struct BcEntry {
    desc: hamlet_vk::BcImageDesc,
    /// Frontend sampled slots already queued for binding.
    bound: std::collections::HashSet<u32>,
}

/// GPU-owned BC textures by resource key, with the work queued for the presenter.
#[derive(Default)]
pub struct BcState {
    next_id: u64,
    by_res: HashMap<u64, BcEntry>,
    /// `(image, slot)` waiting for the presenter to create the image and bind the slot.
    pending: Vec<(hamlet_vk::BcImageDesc, u32)>,
    /// `(sampled key, slot)` of destroyed resources: reset the slot, then release the index.
    gone: Vec<(u64, u32)>,
    /// `(image id, present it was retired at)`: destroyed `FRAMES_IN_FLIGHT + 1` presents later.
    retired: Vec<(u64, u64)>,
    pub promoted: u64,
    pub destroyed: u64,
    pub slots_bound: u64,
}

/// Lookup key for an extra bindless view slot owned by a target/volume resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AliasSlotKey {
    Format(u32),
    FormatMip { dxgi_format: u32, first_mip: u16, mip_count: u16 },
    Stencil,
    MipUav(u16),
}

/// Parent resource descriptor carried by [`PendingTargetAlias`] so the presenter always
/// ensures the underlying image exists before creating the alias view (race-free).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingTargetAliasKind {
    Target(RenderTargetDesc),
    TargetMip { desc: RenderTargetDesc, first_mip: u16, mip_count: u16 },
    TargetStencil(RenderTargetDesc),
    TargetMipUav { desc: RenderTargetDesc, mip: u16 },
    Volume(hamlet_vk::VolumeDesc),
}

/// A format-reinterpreted `SAMPLED`-only alias view queued for a 2D target or 3D/1D volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingTargetAlias {
    pub key: u64,
    pub dxgi_format: u32,
    pub srv_index: u32,
    pub kind: PendingTargetAliasKind,
}

/// One sampled texture: mip `0..` of a linear (Hamlet layout) 2D subresource in title memory,
/// uploaded into its frontend bindless index whenever its bytes change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledTexture {
    pub key: u64,
    /// Frontend bindless index written into the SRV slots.
    pub index: u32,
    /// The `ID3D12Resource*` it was created from (`None` for placed raw views).
    pub resource: Option<u64>,
    /// Host address the plan's offsets are relative to (the resource's first byte), or the
    /// reserved GPU VA when `pages` is set.
    pub ptr: u64,
    /// Texels come from pool pages mapped into a reserved resource (see
    /// [`crate::texsrc::TexSourceState::gather`]).
    pub pages: bool,
    /// Pixel extent of the first uploaded mip.
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    pub dxgi_format: u32,
    /// A `TEXTURE1D` (uploaded as a 1D image, bindings 0 / 4).
    pub one_d: bool,
    /// Present count when a view of it was last created (eviction under index pressure).
    pub last_touch: u64,
    /// Row pitch of the first subresource (0 for tiled data).
    pub row_pitch: u32,
    /// Bytes read from `ptr` for the upload (the plan's span).
    pub bytes: u64,
    /// How the read bytes become packed mip-major upload data.
    pub plan: Arc<crate::texsrc::UploadPlan>,
    /// Deterministic shape+view+detile signature for O(1) same-shape fast-path checks.
    pub shape_sig: u64,
    /// Resource desc text (dumps and logs).
    pub label: Arc<str>,
    /// Content hash of the last upload (`None` = never uploaded).
    pub uploaded_hash: Option<u64>,
    pub uploads: u32,
    /// Last check failed (unreadable memory or the presenter rejected the texels).
    pub failed: bool,
    /// Presents to skip before the next content check (backs off for textures that keep changing).
    pub skip: u32,
    /// Consecutive content checks that found the uploaded bytes unchanged (checks of a
    /// texture that stays the same back off, up to [`crate::vk_bridge::UNCHANGED_MAX_SKIP`]).
    pub unchanged: u32,
    /// Consecutive non-paged `Unreadable` checks (independent of `unchanged`, backing off
    /// `6 -> 12 -> 24 -> 60` presents and resetting on any readable check or dirty mark).
    pub unreadable_streak: u8,
    /// m6 p3m4: texels are written by GPU copies into a presenter-owned BC image; the CPU
    /// copy of the texture is never uploaded over it.
    pub gpu_owned: bool,
    /// A write through an API Hamlet sees (`Unmap`, `WriteToSubresource`, `CopyBufferRegion`,
    /// XG `CopyIntoSubresource`, page mappings ...) covered its bytes since the last check: it is
    /// checked on the next present, ahead of the round-robin ([`GpuMemory::mark_sampled_dirty`]).
    pub dirty: bool,
    /// Small (at most [`crate::vk_bridge::DYNAMIC_TEXTURE_MAX_BYTES`]) and either rewritten
    /// after its first upload or still all zero: a texture the title fills on the CPU while it
    /// is in use (glyph atlases). Checked every [`crate::vk_bridge::DYNAMIC_MAX_SKIP`] + 1
    /// presents at least, outside the round-robin budget order.
    pub dynamic: bool,
    /// Paged texture that was previously uploaded and then had all of its backing pages unmapped
    /// (its frontend `VkImage` was released via `unmapped_released`). Preferred for reclamation if
    /// emergency index pressure ever fires, without targeting never-uploaded pending views.
    pub unloaded: bool,
    /// Whether the presenter currently holds (or previously received) a frontend `VkImage` at
    /// `self.index` for this key. Preserved across shape replacements in [`GpuMemory::track_sampled`]
    /// so an `Unreadable` transition after a shape replace still cleans up the orphaned slot.
    pub had_frontend_image: bool,
}

#[derive(Default)]
pub struct SampledTextures {
    pub by_key: HashMap<u64, SampledTexture>,
    /// Round-robin order of keys for content checks.
    pub order: Vec<u64>,
    pub cursor: usize,
    pub uploads: u64,
    pub upload_failures: u64,
    pub upload_bytes: u64,
    /// Keys marked dirty since the last present (see [`SampledTexture::dirty`]).
    pub dirty: Vec<u64>,
    /// Paged texture keys touched by pure page unmaps (`src_va.is_none()`), drained before
    /// `dirty` so fully unmapped textures unload without spending `DirtyCap` or Phase-1 reads.
    pub unmapped_dirty: Vec<u64>,
    /// Deduplication and live-membership set for [`Self::unmapped_dirty`].
    pub unmapped_dirty_set: HashSet<u64>,
    /// Dirty marks by the API that wrote (`via`), and the textures they marked.
    pub dirty_by_via: BTreeMap<&'static str, u64>,
    /// Rotation of the dynamic-texture pass.
    pub dyn_cursor: usize,
    dirty_logged: HashMap<(u64, &'static str), u32>,
    /// m6 p3la: address bucket ([`SAMPLED_BUCKET_SHIFT`]) -> keys of the textures whose
    /// `[ptr, ptr + bytes)` touches it, so a write finds its textures without a scan of the
    /// whole set ([`GpuMemory::mark_sampled_dirty`]). May hold stale keys (checked on use).
    buckets: HashMap<u64, Vec<u64>>,
}

/// 1 MiB address buckets of the sampled-texture reverse index.
pub const SAMPLED_BUCKET_SHIFT: u32 = 20;

/// Buckets of `[ptr, ptr + bytes)`.
fn sampled_buckets(ptr: u64, bytes: u64) -> std::ops::RangeInclusive<u64> {
    (ptr >> SAMPLED_BUCKET_SHIFT)..=(ptr.saturating_add(bytes.max(1) - 1) >> SAMPLED_BUCKET_SHIFT)
}

impl SampledTextures {
    /// Track `t` (new key, or a new shape for a tracked key).
    pub fn insert(&mut self, t: SampledTexture) {
        let key = t.key;
        let (ptr, bytes, enqueue) = (t.ptr, t.bytes, t.dirty && !t.gpu_owned);
        self.unmapped_dirty_set.remove(&key);
        match self.by_key.insert(key, t) {
            Some(old) => {
                if (old.ptr, old.bytes) != (ptr, bytes) {
                    self.unindex(key, old.ptr, old.bytes);
                    self.index(key, ptr, bytes);
                }
                if enqueue && !old.dirty {
                    self.dirty.push(key);
                }
            }
            None => {
                self.order.push(key);
                self.index(key, ptr, bytes);
                if enqueue {
                    self.dirty.push(key);
                }
            }
        }
    }

    /// Stop tracking `key` (set, round-robin order, dirty queue and reverse index).
    pub fn remove_key(&mut self, key: u64) -> Option<SampledTexture> {
        let t = self.by_key.remove(&key)?;
        self.order.retain(|k| *k != key);
        self.dirty.retain(|k| *k != key);
        self.unmapped_dirty_set.remove(&key);
        self.unmapped_dirty.retain(|k| *k != key);
        self.unindex(key, t.ptr, t.bytes);
        Some(t)
    }

    fn index(&mut self, key: u64, ptr: u64, bytes: u64) {
        for b in sampled_buckets(ptr, bytes) {
            self.buckets.entry(b).or_default().push(key);
        }
    }

    fn unindex(&mut self, key: u64, ptr: u64, bytes: u64) {
        for b in sampled_buckets(ptr, bytes) {
            if let Some(v) = self.buckets.get_mut(&b) {
                v.retain(|k| *k != key);
                if v.is_empty() {
                    self.buckets.remove(&b);
                }
            }
        }
    }

    /// Keys of the tracked textures overlapping `[addr, addr + len)` (each once).
    pub fn keys_overlapping(&self, addr: u64, len: u64) -> Vec<u64> {
        let end = addr.saturating_add(len);
        let overlaps = |t: &SampledTexture| t.ptr < end && addr < t.ptr.saturating_add(t.bytes);
        let r = sampled_buckets(addr, len);
        // A write wider than the set has buckets: one pass over the set is cheaper.
        if r.end() - r.start() >= self.by_key.len() as u64 {
            return self.by_key.values().filter(|t| overlaps(t)).map(|t| t.key).collect();
        }
        let mut out: Vec<u64> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for b in r {
            for k in self.buckets.get(&b).into_iter().flatten() {
                if seen.insert(*k) && self.by_key.get(k).is_some_and(overlaps) {
                    out.push(*k);
                }
            }
        }
        out
    }
}

/// Streaming 64-bit content hasher producing bit-identical output to [`content_hash`] without
/// requiring a contiguous buffer (zero-alloc page-by-page texture hashing).
pub struct ContentHasher {
    h: [u64; 4],
    rem: [u8; 32],
    fill: usize,
}

impl ContentHasher {
    const M: u64 = 0x0000_0100_0000_01b3;

    pub fn new(total_len: usize) -> Self {
        let seed = 0x9E37_79B9_7F4A_7C15u64 ^ total_len as u64;
        Self {
            h: [seed, seed.rotate_left(16), seed.rotate_left(32), seed.rotate_left(48)],
            rem: [0u8; 32],
            fill: 0,
        }
    }

    #[inline]
    fn feed_block(&mut self, c: &[u8]) {
        for (i, lane) in self.h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
            *lane = (*lane ^ w).wrapping_mul(Self::M).rotate_left(29);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.fill > 0 {
            let take = (32 - self.fill).min(data.len());
            self.rem[self.fill..self.fill + take].copy_from_slice(&data[..take]);
            self.fill += take;
            data = &data[take..];
            if self.fill == 32 {
                let blk = self.rem;
                self.feed_block(&blk);
                self.fill = 0;
            }
        }
        let mut blocks = data.chunks_exact(32);
        for c in &mut blocks {
            self.feed_block(c);
        }
        let tail = blocks.remainder();
        if !tail.is_empty() {
            self.rem[..tail.len()].copy_from_slice(tail);
            self.fill = tail.len();
        }
    }

    pub fn update_zeros(&mut self, mut n: usize) {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        while n > 0 {
            let k = n.min(ZEROS.len());
            self.update(&ZEROS[..k]);
            n -= k;
        }
    }

    pub fn finish(self) -> u64 {
        let mut out = self.h[0] ^ self.h[1].rotate_left(17) ^ self.h[2].rotate_left(31) ^ self.h[3].rotate_left(47);
        for &b in &self.rem[..self.fill] {
            out = (out ^ b as u64).wrapping_mul(Self::M);
        }
        out
    }
}

/// Fast 64-bit content hash: four independent lanes over 32-byte blocks (no serial
/// dependency between neighbouring words), then the tail bytes.
pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut h = ContentHasher::new(bytes.len());
    h.update(bytes);
    h.finish()
}

impl Default for GpuMemory {
    fn default() -> Self {
        let vb_slab = HostAlloc::new_pooled(VB_SLAB_BYTES);
        let me = Self {
            ranges: Mutex::new(BTreeMap::new()),
            alias: RwLock::new(GuestAliasSpace::new()),
            adopt_lock: Mutex::new(()),
            vb_slab,
            vb_next: AtomicU64::new(0),
            unresolved: AtomicU64::new(0),
            null_views_unresolved: AtomicU64::new(0),
            virtual_resolved: AtomicU64::new(0),
            high_window_2gib_crossings: AtomicU64::new(0),
            vb_clamped: AtomicU64::new(0),
            poison_roots_unresolved: AtomicU64::new(0),
            adopted: AtomicU64::new(0),
            adopted_runs: Mutex::new(Vec::new()),
            textures: Mutex::new(TextureIndices::default()),
            pending_targets: Mutex::new(Vec::new()),
            sampled: Mutex::new(SampledTextures::default()),
            evicted: Mutex::new(Vec::new()),
            evicted_total: AtomicU64::new(0),
            unmapped_released: AtomicU64::new(0),
            shape_replaces: AtomicU64::new(0),
            texture_ranges: Mutex::new(BTreeMap::new()),
            storage: Mutex::new(HashMap::new()),
            pending_storage: Mutex::new(Vec::new()),
            pending_volumes: Mutex::new(Vec::new()),
            volumes_queued: AtomicU64::new(0),
            storage_failures: AtomicU64::new(0),
            target_bases: Mutex::new(BTreeMap::new()),
            target_aliases: Mutex::new(HashMap::new()),
            aliases_by_target: Mutex::new(HashMap::new()),
            pending_aliases: Mutex::new(Vec::new()),
            retired_aliases: Mutex::new(Vec::new()),
            bc: Mutex::new(BcState::default()),
            code_copies: Mutex::new(HashMap::new()),
            rebar_slabs: RwLock::new(Vec::new()),
            vram_mirror_active: std::sync::atomic::AtomicBool::new(false),
            sparse_va_active: std::sync::atomic::AtomicBool::new(false),
            mirror_seen_cache: (0..65_536).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
            mirror_queued_pages: Mutex::new(HashMap::new()),
            pending_mirror_pages: Mutex::new(Vec::new()),
            pending_gpu_uav_writes: Mutex::new(HashMap::new()),
            pending_gpu_uav_guest_writes: Mutex::new(HashMap::new()),
            pending_image_excludes: Mutex::new(Vec::new()),
            gpu_writable_seen_cache: (0..65_536).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
            gpu_writable_seen_pages: Mutex::new(HashSet::new()),
            pending_gpu_writable_excludes: Mutex::new(Vec::new()),
            pending_gpu_writable_guest_excludes: Mutex::new(HashMap::new()),
        };
        if let Some(s) = &me.vb_slab {
            me.register_range(s.ptr() as u64, s.len() as u64);
        }
        me
    }
}

impl GpuMemory {
    /// Host address of a GPU-visible copy of `code`, for native code that never exists in
    /// title memory (compressed FSSM records). Registered as a GPU range so `guest_va`
    /// resolves it; one copy per distinct code; 0 if the allocation failed.
    pub fn code_copy(&self, code: &[u8]) -> u64 {
        let mut m = self.code_copies.lock().unwrap();
        let Some(a) = m.entry(fnv1a64(code)).or_insert_with(|| HostAlloc::new_pooled(code.len())).as_ref() else {
            return 0;
        };
        // SAFETY: `a` holds at least `code.len()` writable bytes and does not overlap `code`.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), a.ptr(), code.len()) };
        let (host, len) = (a.ptr() as u64, a.len() as u64);
        drop(m);
        self.register_range(host, len);
        host
    }

    /// Look up an already-allocated [`Self::code_copy`] by its FNV-1a 64 hash (for derived PSOs
    /// after the base PSO released its raw RDNA bytecode).
    pub fn code_copy_by_hash(&self, hash: u64) -> Option<u64> {
        let m = self.code_copies.lock().unwrap();
        m.get(&hash).and_then(|o| o.as_ref()).map(|a| a.ptr() as u64)
    }

    /// Record a GPU-visible host range (a larger range at the same base wins).
    pub fn register_range(&self, host: u64, len: u64) {
        if host == 0 || len == 0 {
            return;
        }
        let mut r = self.ranges.lock().unwrap();
        let e = r.entry(host).or_insert(0);
        *e = (*e).max(len);
    }

    /// Forget the range registered at host with exactly len bytes (its object was
    /// destroyed; a larger range at the same base, e.g. the heap, stays). Existing aliases
    /// stay mapped.
    pub fn unregister_range(&self, host: u64, len: u64) {
        let mut r = self.ranges.lock().unwrap();
        if r.get(&host) == Some(&len) {
            r.remove(&host);
        }
    }

    /// Record texture resource `proxy` backed at `[va, va + len)`.
    pub fn register_texture(&self, va: u64, len: u64, proxy: usize) {
        if va != 0 && len != 0 {
            let prev = self.texture_ranges.lock().unwrap_or_else(|p| p.into_inner()).insert(va, (len, proxy));
            if let Some((old_len, _)) = prev {
                self.note_image_exclude_range(va, old_len, false);
            }
            self.note_image_exclude_range(va, len, true);
        }
    }

    /// Forget texture resource `proxy` registered at `va`.
    pub fn unregister_texture(&self, va: u64, proxy: usize) {
        let mut t = self.texture_ranges.lock().unwrap();
        if let Some(&(len, p)) = t.get(&va)
            && p == proxy
        {
            t.remove(&va);
            drop(t);
            self.note_image_exclude_range(va, len, false);
        }
    }

    /// The texture resource whose backing contains `va`: `(proxy, base VA)`. When several
    /// alias the address, the one starting closest below it wins.
    pub fn texture_at(&self, va: u64) -> Option<(usize, u64)> {
        let t = self.texture_ranges.lock().unwrap();
        t.range(..=va).rev().take(64).find(|(b, (l, _))| va - **b < *l).map(|(b, (_, p))| (*p, *b))
    }

    /// Largest registered range covering `[host, host + byte_len.max(1))`.
    fn containing_range_for(&self, host: u64, byte_len: u64) -> Option<(u64, u64)> {
        let need_end = host.checked_add(byte_len.max(1))?;
        let r = self.ranges.lock().unwrap();
        r.range(..=host)
            .filter(|(b, l)| (**b).saturating_add(**l) >= need_end)
            .max_by_key(|(_, l)| **l)
            .map(|(b, l)| (*b, *l))
    }

    /// Remaining byte extent of the tightest registered resource/range covering `host_va`.
    ///
    /// - When [`Self::is_sparse_va_active`] is `true` (`HAMLET_SPARSE_VA=1`): explicit registered
    ///   `D3D12Resource` / non-adopted ranges are returned in full, while untyped `ADOPTED` title
    ///   heap runs and GPU-only reservations fall back to a tight single 64 KiB page
    ///   (`GUEST_PAGE_SIZE`, clamped to remaining bytes) so a root UAV inside a 16 MiB `ADOPTED`
    ///   run never marks 256 unrelated heap pages as GPU-dirty.
    /// - When [`Self::is_sparse_va_active`] is `false` (`HAMLET_SPARSE_VA=0`): preserves exact
    ///   M7-V1 behavior (tightest registered range including adopted runs -> `alias.max_remaining_at`
    ///   -> full GPU-only reservation remaining extent -> `GUEST_PAGE_SIZE`).
    pub fn bound_extent_from(&self, host_va: u64) -> u64 {
        if host_va < 0x10000 {
            return 0;
        }
        if !self.is_sparse_va_active() {
            {
                let r = self.ranges.lock().unwrap();
                if let Some((&base, &len)) = r
                    .range(..=host_va)
                    .filter(|(b, l)| (**b).saturating_add(**l) > host_va)
                    .min_by_key(|(_, l)| **l)
                {
                    let rem = base.saturating_add(len).saturating_sub(host_va);
                    if rem > 0 {
                        return rem;
                    }
                }
            }
            if let Some((_, rem)) = self.alias.read().unwrap().max_remaining_at(host_va)
                && rem > 0
            {
                return rem;
            }
            if let Some((base, len)) = crate::sys::gpu_only_reservation_of(host_va as usize) {
                let rem = (base as u64).saturating_add(len as u64).saturating_sub(host_va);
                if rem > 0 {
                    return rem;
                }
            }
            return hamlet_vk::page_table::GUEST_PAGE_SIZE;
        }
        let adopted_ranges: Vec<(u64, u64)> = self
            .adopted_runs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|&(b, l, _)| (b, l))
            .collect();
        {
            let r = self.ranges.lock().unwrap();
            if let Some((&base, &len)) = r
                .range(..=host_va)
                .filter(|&(b, l)| {
                    (*b).saturating_add(*l) > host_va
                        && !adopted_ranges.iter().any(|&(ab, al)| ab == *b && al == *l)
                })
                .min_by_key(|(_, l)| **l)
            {
                let rem = base.saturating_add(len).saturating_sub(host_va);
                if rem > 0 {
                    return rem;
                }
            }
        }
        {
            let alias = self.alias.read().unwrap();
            if let Some(rem) = alias
                .regions()
                .iter()
                .filter(|r| !r.adopted && !r.virtual_only && host_va >= r.host_base && host_va - r.host_base < r.len)
                .map(|r| r.host_base.saturating_add(r.len).saturating_sub(host_va))
                .min()
                && rem > 0
            {
                return rem;
            }
            if let Some(rem) = alias
                .regions()
                .iter()
                .filter(|r| r.adopted && !r.virtual_only && host_va >= r.host_base && host_va - r.host_base < r.len)
                .map(|r| r.host_base.saturating_add(r.len).saturating_sub(host_va))
                .min()
                && rem > 0
            {
                return rem.min(hamlet_vk::page_table::GUEST_PAGE_SIZE);
            }
        }
        if let Some((base, len)) = crate::sys::gpu_only_reservation_of(host_va as usize) {
            let rem = (base as u64).saturating_add(len as u64).saturating_sub(host_va);
            if rem > 0 {
                return rem.min(hamlet_vk::page_table::GUEST_PAGE_SIZE);
            }
        }
        hamlet_vk::page_table::GUEST_PAGE_SIZE
    }

    /// Update the known host-mapped ReBAR slab ranges (`(host_base, size)`).
    pub fn set_rebar_slabs(&self, slabs: &[(u64, u64)]) {
        let mut g = self.rebar_slabs.write().unwrap_or_else(|e| e.into_inner());
        g.clear();
        g.extend_from_slice(slabs);
    }

    /// `true` when `host` falls inside a registered ReBAR `DEVICE_LOCAL` buffer slab.
    pub fn is_rebar_addr(&self, host: u64) -> bool {
        if host == 0 {
            return false;
        }
        let g = self.rebar_slabs.read().unwrap_or_else(|e| e.into_inner());
        g.iter().any(|&(base, size)| host >= base && host - base < size)
    }

    /// Adopt the committed read-write title-memory run containing `host`, clipped against
    /// existing adopted regions. When `require_full_span` is `true`, only returns the run if
    /// it actually covers `[host, host + span)` (so an oversized view on a smaller registered
    /// allocation falls back cleanly to its registered range rather than spuriously adopting it).
    /// When `[host, host + span)` straddles a 256 MiB chunk boundary or an existing adopted-run
    /// seam, bridges the full requested span (up to `MAX_ADOPTED_BYTES`, never crossing a 2 GiB
    /// sparse chunk boundary) instead of truncating at the 256 MiB grid mark.
    fn try_adopt_run(&self, host: u64, span: u64, require_full_span: bool, tag: &'static str) -> Option<(u64, u64)> {
        if crate::sys::is_host_slab_addr(host as usize) || self.is_rebar_addr(host) {
            return None;
        }
        let min_len = if require_full_span {
            usize::try_from(span.max(1)).ok()?
        } else {
            span.clamp(1, MAX_ADOPTED_BYTES as u64) as usize
        };
        let (raw_base, raw_len) = crate::sys::committed_rw_run_covering(host as usize, min_len, MAX_ADOPTED_BYTES)?;
        let raw_base = raw_base as u64;
        let raw_end = raw_base.saturating_add(raw_len as u64);
        // Clip against existing adopted regions only so two adopted runs never overlap
        // (never clip against small placed resources inside the same allocation, which
        // would fragment a 256 MiB chunk into tiny/unaligned runs), while bridging
        // full-span / 256 MiB boundary-straddling requests cleanly.
        let existing_adopted: Vec<(u64, u64)> = {
            let alias = self.alias.read().unwrap();
            alias
                .regions()
                .iter()
                .filter(|r| r.adopted && !r.virtual_only)
                .map(|r| (r.host_base, r.host_base.saturating_add(r.len)))
                .collect()
        };
        let (base, end) = clip_adopted_run(raw_base, raw_end, host, span, require_full_span, &existing_adopted)?;
        let len = end - base;
        self.register_range(base, len);
        let n = self.adopted.fetch_add(1, Ordering::Relaxed) + 1;
        self.adopted_runs.lock().unwrap().push((base, len, host));
        crate::pagetrack::register_adopted_run(base, len);
        if n <= 64 {
            // m6 p3m12: who asked, on which thread and in which frame (crash forensics: boot
            // faults of earlier phases follow the adoption of a run within a few log lines).
            eprintln!(
                "[hamlet-d3d12x] adopted title memory run #{n}: host {base:#x}+{len:#x} (asked {host:#x}) by {tag} tid={} frame={}",
                crate::callring::current_thread_id(),
                crate::vk_bridge::present_count()
            );
        }
        Some((base, len))
    }

    /// Guest alias of host address `host` (0 for 0 or an address outside every range).
    ///
    /// An address outside every registered range that lies in committed read-write title
    /// memory (e.g. the front-end's dynamic vertex / index ring, which no D3D12 resource or
    /// heap owns) is adopted: its committed run (at most [`MAX_ADOPTED_BYTES`]) is
    /// registered, aliased, and imported by the presenter on the next present.
    pub fn guest_va(&self, host: u64) -> u64 {
        self.guest_va_checked(host, "other").unwrap_or(0)
    }

    /// [`Self::guest_va`] that tells an unresolvable address apart: `None` when `host != 0` and
    /// no range holds it (the caller then writes a null descriptor or the poison VA instead of
    /// a usable base 0). `tag` names the caller in the unresolved-address log.
    pub fn guest_va_checked(&self, host: u64, tag: &'static str) -> Option<u64> {
        self.guest_va_range_checked(host, 1, tag)
    }

    /// Range-checked [`Self::guest_va_checked`]: ensures the returned guest alias belongs to a
    /// single contiguous [`AliasRegion`] covering `[host, host + byte_len.max(1))` whenever one
    /// exists (or can be registered/adopted), falling back to a smaller registered range only for
    /// oversized views on standalone allocations.
    pub fn guest_va_range_checked(&self, host: u64, byte_len: u64, tag: &'static str) -> Option<u64> {
        self.guest_va_range_inner(host, byte_len, false, false, tag)
    }

    /// [`Self::guest_va_checked`] that falls back to the 60 GiB high guest window when the low
    /// 4 GiB alias space is exhausted. Safe for 64-bit BVH / acceleration-structure addresses.
    pub fn guest_va_high_ok(&self, host: u64, tag: &'static str) -> Option<u64> {
        self.guest_va_range_inner(host, 1, false, true, tag)
    }

    /// Strict full-span [`Self::guest_va_high_ok`]: returns `Some(guest_va)` only when a single
    /// contiguous [`AliasRegion`] covers the entire `[host, host + byte_len.max(1))` span,
    /// falling back to the 60 GiB high guest window when the low 4 GiB space is full. Safe for
    /// 64-bit `VkPageTable` BVH refit ranges and `HostMemoryImporter` GPU copies.
    pub fn guest_va_range_high_ok(&self, host: u64, byte_len: u64, tag: &'static str) -> Option<u64> {
        self.guest_va_range_inner(host, byte_len, true, true, tag)
    }

    /// Strict range-checked translation: returns `Some(guest_va)` only when a single contiguous
    /// [`AliasRegion`] covers the entire `[host, host + byte_len.max(1))` span (never falling
    /// back to a shorter region). Used by GPU copies and page remaps so partial coverage falls
    /// back safely to the CPU path instead of overrunning into an adjacent guest page.
    pub fn guest_va_range_strict(&self, host: u64, byte_len: u64, tag: &'static str) -> Option<u64> {
        self.guest_va_range_inner(host, byte_len, true, false, tag)
    }

    /// Existing guest alias covering the full contiguous span `[host, host + byte_len.max(1))`
    /// without creating or adopting new regions (`None` when `host == 0`, matching
    /// [`Self::existing_guest_va`]).
    pub fn existing_guest_va_range(&self, host: u64, byte_len: u64) -> Option<u64> {
        if host == 0 {
            return None;
        }
        self.alias.read().unwrap().translate_range(host, byte_len.max(1))
    }

    /// Like [`Self::guest_va_range_checked`], also returning the byte span available within the
    /// resolved [`AliasRegion`] starting at `host` (`min(byte_len, max_region_remaining)`).
    pub fn guest_va_range_clamped(&self, host: u64, byte_len: u64, tag: &'static str) -> Option<(u64, u64)> {
        if host == 0 {
            return Some((0, 0));
        }
        let span = byte_len.max(1);
        let _ = self.guest_va_range_inner(host, span, false, false, tag)?;
        let alias = self.alias.read().unwrap();
        let (g, rem) = alias
            .translate_range_with_remaining(host, span)
            .or_else(|| alias.max_remaining_at(host))?;
        Some((g, byte_len.min(rem)))
    }

    fn guest_va_range_inner(
        &self,
        host: u64,
        byte_len: u64,
        require_full_span: bool,
        allow_high: bool,
        tag: &'static str,
    ) -> Option<u64> {
        if host == 0 {
            return Some(0);
        }
        let span = byte_len.max(1);
        if let Some(g) = self.alias.read().unwrap().translate_range(host, span) {
            self.check_high_window_chunk_crossing(g, host, span, tag);
            return Some(g);
        }
        let _adopt_guard = self.adopt_lock.lock().unwrap();
        if let Some(g) = self.alias.read().unwrap().translate_range(host, span) {
            self.check_high_window_chunk_crossing(g, host, span, tag);
            return Some(g);
        }
        if let Some(g) = self.virtual_guest_va_range(host, span) {
            self.check_high_window_chunk_crossing(g, host, span, tag);
            return Some(g);
        }
        let mut newly_adopted = false;
        let found = self.containing_range_for(host, span).or_else(|| {
            let fallback_reg = if !require_full_span && span > 1 {
                self.containing_range_for(host, 1)
            } else {
                None
            };
            let must_cover = require_full_span || fallback_reg.is_some();
            if let Some(run) = self.try_adopt_run(host, span, must_cover, tag) {
                newly_adopted = true;
                return Some(run);
            }
            fallback_reg
        });
        let Some((base, len)) = found else {
            let n = self.unresolved.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 24 && host > 0xFFFF {
                // m6 p3c §2.4 C2: what the OS says the memory is.
                let q = crate::sys::query_info(host as usize).map_or_else(
                    || "VirtualQuery failed".to_string(),
                    |m| {
                        format!(
                            "state={:#x} protect={:#x} type={:#x} alloc_base={:#x} alloc_protect={:#x} region={:#x}+{:#x}",
                            m.state, m.protect, m.kind, m.allocation_base, m.allocation_protect, m.base_address, m.region_size
                        )
                    },
                );
                let own = hamlet_vk::own_ranges::overlap(host, 1).map(|o| format!(" HAMLET-OWNED {}", o.name)).unwrap_or_default();
                eprintln!("[hamlet-d3d12x] unresolved GPU address #{n} ({tag}): host {host:#x} (no registered range, not committed RW title memory) [{q}]{own}");
            }
            return None;
        };
        let adopted = newly_adopted || self.adopted_runs.lock().unwrap().iter().any(|&(b, l, _)| b == base && l == len);
        let share_enclosing = self.is_sparse_va_active()
            && ((base & (hamlet_vk::page_table::GUEST_PAGE_SIZE - 1)) != 0
                || len < hamlet_vk::page_table::GUEST_PAGE_SIZE);
        let mut alias = self.alias.write().unwrap();
        let r = if share_enclosing {
            alias.alias_sharing_enclosing_page_ex(base, len, adopted, allow_high)
        } else if allow_high {
            alias.alias_high_fallback(base, len, adopted)
        } else if adopted {
            alias.alias_adopted(base, len)
        } else {
            alias.alias(base, len)
        };
        let (free_low, free_high) = if r.is_none() { (alias.free_pages(), alias.free_high_pages()) } else { (0, 0) };
        drop(alias);
        match r {
            Some(g) => {
                let off = host - base;
                let gva = g + off;
                let checked_span = span.min(len.saturating_sub(off));
                self.check_high_window_chunk_crossing(gva, host, checked_span, tag);
                Some(gva)
            }
            None => {
                self.unresolved.fetch_add(1, Ordering::Relaxed);
                static EXHAUST_LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = EXHAUST_LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 {
                    eprintln!(
                        "[hamlet-d3d12x] alias space exhausted #{n} ({tag}): host={host:#x} range={base:#x}+{len:#x} allow_high={allow_high} free_low={free_low} free_high={free_high}"
                    );
                }
                None
            }
        }
    }

    /// Test helper: guest base of a buffer view at `host` with `records` elements when element
    /// byte size is not known (production callers use [`Self::buffer_view_base_sized`]).
    #[cfg(test)]
    pub fn buffer_view_base(&self, host: u64, records: u32) -> (u64, u32) {
        self.buffer_view_base_sized(host, 1, records)
    }

    /// [`Self::buffer_view_base`] with the view's exact byte span `byte_len` so the returned
    /// guest alias covers `[host, host + byte_len)` within one contiguous alias region.
    pub fn buffer_view_base_sized(&self, host: u64, byte_len: u64, records: u32) -> (u64, u32) {
        self.buffer_view_base_sized_ex(host, byte_len, records, false)
    }

    /// Like [`Self::buffer_view_base_sized`], distinguishing SRV (`is_uav == false`, read-only
    /// promotion candidate) from UAV (`is_uav == true`). Descriptor-table UAV writes are never
    /// tracked at execution time, so UAV pages are always marked `gpu_write_excluded` (coherent
    /// `VkHostMemory`, or a `HOST_CACHED` **Spill Slab** under hardware sparse VA) and never
    /// promoted to ReBAR, without spuriously marking them `VramGpuDirty` at descriptor creation.
    pub fn buffer_view_base_sized_ex(&self, host: u64, byte_len: u64, records: u32, is_uav: bool) -> (u64, u32) {
        match self.guest_va_range_checked(host, byte_len, "buffer_view") {
            Some(0) => (0, 0),
            Some(g) => {
                if is_uav {
                    self.note_gpu_writable_range(host, byte_len.max(1));
                } else {
                    self.note_buffer_mirror_range(host, byte_len.max(1), true);
                }
                (g, records)
            }
            None => {
                self.null_views_unresolved.fetch_add(1, Ordering::Relaxed);
                (0, 0)
            }
        }
    }

    /// Native CBV slot of `[host, host + size)`; null (size 0) when unresolvable.
    pub fn cbv_slot_checked(&self, host: u64, size: u64) -> [u64; 2] {
        match self.guest_va_range_checked(host, size, "cbv") {
            Some(0) => cbv_slot(0, 0),
            Some(g) => {
                self.note_buffer_mirror_range(host, size.max(1), true);
                cbv_slot(g, size)
            }
            None => {
                self.null_views_unresolved.fetch_add(1, Ordering::Relaxed);
                cbv_slot(0, 0)
            }
        }
    }

    /// Guest address of a root view or descriptor table at `host`: an unresolvable address
    /// points at the poison window, so no offset from it can reach title memory.
    pub fn root_guest_va(&self, host: u64, tag: &'static str) -> u64 {
        self.root_guest_va_ex(host, tag, false)
    }

    /// Like [`Self::root_guest_va`], distinguishing read-only root views (`is_uav == false`) from
    /// root UAV bindings (`is_uav == true`, resolved to their real bound extent and marked
    /// `gpu_write_excluded` instead of promoted to ReBAR).
    pub fn root_guest_va_ex(&self, host: u64, tag: &'static str, is_uav: bool) -> u64 {
        match self.guest_va_checked(host, tag) {
            Some(g) => {
                if host != 0 {
                    if is_uav {
                        let ext = self.bound_extent_from(host);
                        self.note_gpu_writable_range(host, ext);
                    } else {
                        self.note_buffer_mirror_range(host, 4096, true);
                    }
                }
                g
            }
            None => {
                self.poison_roots_unresolved.fetch_add(1, Ordering::Relaxed);
                hamlet_vk::page_table::POISON_GUEST_VA
            }
        }
    }

    /// Synchronize the runtime sparse VA active state with `VkPageTable::is_sparse()`.
    pub fn set_sparse_va_active(&self, active: bool) {
        self.sparse_va_active.store(active, Ordering::Release);
    }

    /// `true` when hardware sparse VA (`VkPageTable::is_sparse`) is active on the runtime.
    pub fn is_sparse_va_active(&self) -> bool {
        self.sparse_va_active.load(Ordering::Acquire)
    }

    /// Enable or disable demand-promotion queueing to match the attached presenter's
    /// [`hamlet_vk::VramMirrorPool::is_enabled`] state (`HAMLET_VRAM_MIRROR=0` stays zero-cost).
    pub fn set_vram_mirror_active(&self, active: bool) {
        let prev = self.vram_mirror_active.swap(active, Ordering::Release);
        if !active && prev {
            self.pending_mirror_pages.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.mirror_queued_pages.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.pending_gpu_uav_writes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.pending_gpu_uav_guest_writes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.pending_image_excludes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.pending_gpu_writable_excludes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.pending_gpu_writable_guest_excludes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.gpu_writable_seen_pages.lock().unwrap_or_else(|p| p.into_inner()).clear();
            for slot in self.mirror_seen_cache.iter() {
                slot.store(0, Ordering::Relaxed);
            }
            for slot in self.gpu_writable_seen_cache.iter() {
                slot.store(0, Ordering::Relaxed);
            }
        } else if active && !prev {
            // Queue the Hamlet-owned `vb_slab` right away once unified mirroring attaches, and
            // seed image exclusions for all already-registered texture/RT resources.
            if let Some(s) = &self.vb_slab {
                self.note_buffer_mirror_range(s.ptr() as u64, s.len() as u64, true);
            }
            let existing_tex: Vec<(u64, u64)> = self
                .texture_ranges
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .map(|(&va, &(len, _))| (va, len))
                .collect();
            if !existing_tex.is_empty() {
                let mut ex = self.pending_image_excludes.lock().unwrap_or_else(|p| p.into_inner());
                for (va, len) in existing_tex {
                    ex.push((va, len, true));
                }
            }
        }
    }

    /// Record that host byte range `[host_va .. host_va + byte_len)` is referenced by a GPU
    /// buffer (CBV, SRV/UAV buffer, VB, IB, indirect args, root table, CopyBuffer), queuing
    /// any newly touched 64 KiB pages for demand promotion into ReBAR **Physical Mirror Page**s.
    ///
    /// Lock-free O(1) fast path in steady state when pages were already queued; zero work when
    /// `HAMLET_VRAM_MIRROR=0`.
    pub fn note_buffer_mirror_range(&self, host_va: u64, byte_len: u64, explicit_buffer: bool) {
        if !self.vram_mirror_active.load(Ordering::Acquire) || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() || self.is_rebar_addr(host_va) {
            return;
        }
        // Cap single-call page span to 256 MiB (4096 pages) so pathological sentinel sizes cannot stall.
        const MAX_PAGES_PER_NOTE: u64 = 4096;
        let first_hp = host_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
        let end_va = host_va.saturating_add(byte_len - 1);
        let last_hp = (end_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT).min(first_hp.saturating_add(MAX_PAGES_PER_NOTE - 1));
        let sparse_va = self.is_sparse_va_active();
        let tag_bit = if explicit_buffer { 1u64 << 63 } else { 0 };
        let mask = self.mirror_seen_cache.len() - 1;
        let mut misses: Vec<u64> = Vec::new();
        for hp in first_hp..=last_hp {
            let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & mask;
            if (!sparse_va || !explicit_buffer)
                && self.gpu_writable_seen_cache[slot].load(Ordering::Relaxed) == hp
            {
                continue;
            }
            let want = (hp & 0x7FFF_FFFF_FFFF_FFFF) | tag_bit;
            let cur = self.mirror_seen_cache[slot].load(Ordering::Relaxed);
            // A hit with explicit=true also covers passive explicit=false requests.
            if cur == want || (!explicit_buffer && cur == ((hp & 0x7FFF_FFFF_FFFF_FFFF) | (1u64 << 63))) {
                continue;
            }
            // Only promote pages whose CPU writes can actually be tracked (Tier 1 `MEM_WRITE_WATCH`
            // private pages OR Tier 2/3 registered physical pool pages / section views). Untracked
            // private pages (e.g. `MEM_REPLACE_PLACEHOLDER` commits or non-write-watched fallback
            // allocations) stay on coherent `VkHostMemory` so they can never freeze stale in VRAM.
            let page_va = (hp << hamlet_vk::page_table::GUEST_PAGE_SHIFT) as usize;
            if !crate::mirror_sync::is_pool_host_va(page_va as u64) && !crate::sys::is_write_watched(page_va) {
                continue;
            }
            self.mirror_seen_cache[slot].store(want, Ordering::Relaxed);
            misses.push(hp);
        }
        if misses.is_empty() {
            return;
        }
        let mut newly_queued = Vec::new();
        {
            let mut seen = self.mirror_queued_pages.lock().unwrap_or_else(|p| p.into_inner());
            for hp in misses {
                match seen.get_mut(&hp) {
                    Some(prev_explicit) => {
                        if explicit_buffer && !*prev_explicit {
                            *prev_explicit = true;
                            newly_queued.push((hp, true));
                        }
                    }
                    None => {
                        seen.insert(hp, explicit_buffer);
                        newly_queued.push((hp, explicit_buffer));
                    }
                }
            }
        }
        if !newly_queued.is_empty() {
            let mut pending = self.pending_mirror_pages.lock().unwrap_or_else(|p| p.into_inner());
            pending.extend(newly_queued);
        }
    }

    /// Forget mirror-promotion and GPU-writable exclusion tracking for unmapped/freed host ranges
    /// so recycled addresses re-promote or re-exclude cleanly on subsequent reuse.
    pub fn forget_mirror_host_ranges(&self, ranges: &[(u64, u64)]) {
        for &(base, len) in ranges {
            crate::bvh::invalidate_built_blas_meta_range(base, len);
        }
        if !self.vram_mirror_active.load(Ordering::Acquire) || ranges.is_empty() {
            return;
        }
        let mask = self.mirror_seen_cache.len() - 1;
        {
            let mut seen = self.mirror_queued_pages.lock().unwrap_or_else(|p| p.into_inner());
            if !seen.is_empty() {
                for &(base, len) in ranges {
                    if base == 0 || len == 0 {
                        continue;
                    }
                    let first_hp = base >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                    let last_hp = base.saturating_add(len - 1) >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                    if last_hp - first_hp <= 4096 {
                        for hp in first_hp..=last_hp {
                            if seen.remove(&hp).is_some() {
                                let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & mask;
                                self.mirror_seen_cache[slot].store(0, Ordering::Relaxed);
                            }
                        }
                    } else {
                        seen.retain(|&hp, _| {
                            if hp >= first_hp && hp <= last_hp {
                                let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & mask;
                                self.mirror_seen_cache[slot].store(0, Ordering::Relaxed);
                                false
                            } else {
                                true
                            }
                        });
                    }
                }
            }
        }
        let mut gw_seen = self.gpu_writable_seen_pages.lock().unwrap_or_else(|p| p.into_inner());
        if !gw_seen.is_empty() {
            let gw_mask = self.gpu_writable_seen_cache.len() - 1;
            for &(base, len) in ranges {
                if base == 0 || len == 0 {
                    continue;
                }
                let first_hp = base >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                let last_hp = base.saturating_add(len - 1) >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
                if last_hp - first_hp <= 4096 {
                    for hp in first_hp..=last_hp {
                        if gw_seen.remove(&hp) {
                            let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & gw_mask;
                            self.gpu_writable_seen_cache[slot].store(0, Ordering::Relaxed);
                        }
                    }
                } else {
                    gw_seen.retain(|&hp| {
                        if hp >= first_hp && hp <= last_hp {
                            let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & gw_mask;
                            self.gpu_writable_seen_cache[slot].store(0, Ordering::Relaxed);
                            false
                        } else {
                            true
                        }
                    });
                }
            }
        }
    }

    /// Record that host byte range `[host_va .. host_va + byte_len)` backs a GPU-writable buffer
    /// (UAV, Readback, CopyDst, ResolveQueryDst, CopyImageToBufferDst) so it is excluded from
    /// ReBAR/Spill promotion and immediately detached back to coherent `VkHostMemory` if resident.
    pub fn note_gpu_writable_range(&self, host_va: u64, byte_len: u64) {
        if !self.vram_mirror_active.load(Ordering::Acquire) || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        if self.is_rebar_addr(host_va) {
            return;
        }
        const MAX_PAGES_PER_NOTE: u64 = 4096;
        if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() {
            // High-window `MEM_RESERVE` virtual reservation: translate via existing alias lookup
            // (never adopting!) so Pool #2 pages passively promoted under this guest range are
            // excluded and detached by `mark_gpu_writable_guest_range_with_flush`.
            if let Some(guest_va) = self.existing_guest_va(host_va) {
                let capped = byte_len.min(MAX_PAGES_PER_NOTE * hamlet_vk::page_table::GUEST_PAGE_SIZE);
                let mut q = self
                    .pending_gpu_writable_guest_excludes
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let entry = q.entry(guest_va).or_insert(0);
                *entry = (*entry).max(capped);
            }
            return;
        }
        let first_hp = host_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT;
        let end_va = host_va.saturating_add(byte_len - 1);
        let last_hp = (end_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT)
            .min(first_hp.saturating_add(MAX_PAGES_PER_NOTE - 1));
        let mask = self.gpu_writable_seen_cache.len() - 1;
        let mut misses: Vec<u64> = Vec::new();
        for hp in first_hp..=last_hp {
            let slot = ((hp.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & mask;
            if self.gpu_writable_seen_cache[slot].load(Ordering::Relaxed) == hp {
                continue;
            }
            self.gpu_writable_seen_cache[slot].store(hp, Ordering::Relaxed);
            misses.push(hp);
        }
        if misses.is_empty() {
            return;
        }
        let mut newly_excluded: Vec<(u64, u64)> = Vec::new();
        {
            let mut seen = self.gpu_writable_seen_pages.lock().unwrap_or_else(|p| p.into_inner());
            let mut run_start: Option<u64> = None;
            let mut run_pages: u64 = 0;
            for hp in misses {
                if seen.insert(hp) {
                    match run_start {
                        Some(s) if s + run_pages == hp => {
                            run_pages += 1;
                        }
                        Some(s) => {
                            newly_excluded.push((
                                s << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                                run_pages << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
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
                newly_excluded.push((
                    s << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                    run_pages << hamlet_vk::page_table::GUEST_PAGE_SHIFT,
                ));
            }
        }
        if !newly_excluded.is_empty() {
            let mut q = self
                .pending_gpu_writable_excludes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            q.extend(newly_excluded);
        }
    }

    /// Drain pending `(host_va, byte_len)` GPU-writable exclusion ranges for the presenter.
    pub fn take_pending_gpu_writable_excludes(&self) -> Vec<(u64, u64)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut q = self
            .pending_gpu_writable_excludes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *q)
    }

    /// Drain pending `(guest_va, byte_len)` GPU-writable exclusion ranges for high-window
    /// (`gpu_only_reservation_of`) virtual reservations.
    pub fn take_pending_gpu_writable_guest_excludes(&self) -> Vec<(u64, u64)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut q = self
            .pending_gpu_writable_guest_excludes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        q.drain().collect()
    }

    /// Drain pending `(raw_host_page_64k, explicit_buffer)` demand-promotion requests for the presenter.
    pub fn take_pending_mirror_pages(&self) -> Vec<(u64, bool)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut pending = self.pending_mirror_pages.lock().unwrap_or_else(|p| p.into_inner());
        if pending.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *pending)
    }

    /// Record a GPU buffer UAV write range `[host_va .. host_va + byte_len)` for the current frame
    /// so affected resident pages transition to [`hamlet_vk::PageOwnerState::VramGpuDirty`].
    pub fn note_gpu_uav_write_range(&self, host_va: u64, byte_len: u64) {
        crate::bvh::invalidate_built_blas_meta_range(host_va, byte_len);
        if !self.vram_mirror_active.load(Ordering::Acquire) || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        if self.is_rebar_addr(host_va) {
            return;
        }
        // Cap single UAV range at 16 MiB so a whole-arena raw descriptor doesn't over-protect
        // unrelated CPU memory inside the same 2 GiB reservation.
        let capped = byte_len.min(16 << 20);
        if crate::sys::gpu_only_reservation_of(host_va as usize).is_some() {
            if let Some(guest_va) = self.existing_guest_va(host_va) {
                let mut q = self
                    .pending_gpu_uav_guest_writes
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let entry = q.entry(guest_va).or_insert(0);
                *entry = (*entry).max(capped);
            }
            return;
        }
        let mut q = self.pending_gpu_uav_writes.lock().unwrap_or_else(|p| p.into_inner());
        let entry = q.entry(host_va).or_insert(0);
        *entry = (*entry).max(capped);
    }

    /// Drain pending GPU buffer UAV write ranges recorded for the submitted frame.
    pub fn take_pending_gpu_uav_writes(&self) -> Vec<(u64, u64)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut q = self.pending_gpu_uav_writes.lock().unwrap_or_else(|p| p.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        q.drain().collect()
    }

    /// Drain pending high-window (`gpu_only_reservation_of`) GPU buffer UAV write ranges
    /// `(guest_va, byte_len)` recorded for the submitted frame.
    pub fn take_pending_gpu_uav_guest_writes(&self) -> Vec<(u64, u64)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut q = self
            .pending_gpu_uav_guest_writes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        q.drain().collect()
    }

    /// Queue an image-exclusion update `(host_va, byte_len, add)` for `VramMirrorPool`.
    pub fn note_image_exclude_range(&self, host_va: u64, byte_len: u64, add: bool) {
        if !self.vram_mirror_active.load(Ordering::Acquire) || host_va < 0x10000 || byte_len == 0 {
            return;
        }
        let mut q = self.pending_image_excludes.lock().unwrap_or_else(|p| p.into_inner());
        q.push((host_va, byte_len, add));
    }

    /// Drain pending image-exclusion updates for the presenter.
    pub fn take_pending_image_excludes(&self) -> Vec<(u64, u64, bool)> {
        if !self.vram_mirror_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut q = self.pending_image_excludes.lock().unwrap_or_else(|p| p.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *q)
    }

    /// Diagnosis text for a host address: its guest alias, the registered range or adopted
    /// title-memory run holding it, and the texture resource over it (crash reports).
    pub fn describe_host(&self, host: u64) -> String {
        let mut out = Vec::new();
        if let Some(g) = self.alias.try_read().ok().and_then(|a| a.translate(host)) {
            out.push(format!("guest {g:#x}"));
        }
        if let Ok(r) = self.ranges.try_lock() {
            if let Some((b, l)) = r.range(..=host).filter(|(b, l)| host - **b < **l).max_by_key(|(_, l)| **l) {
                out.push(format!("range {b:#x}+{l:#x}"));
            }
        }
        if let Ok(a) = self.adopted_runs.try_lock() {
            for (i, (b, l, asked)) in a.iter().enumerate() {
                if host >= *b && host - b < *l {
                    out.push(format!("ADOPTED run #{} {b:#x}+{l:#x} (asked {asked:#x})", i + 1));
                }
            }
        }
        if let Ok(t) = self.texture_ranges.try_lock() {
            if let Some((b, (l, p))) = t.range(..=host).rev().take(64).find(|(b, (l, _))| host - **b < *l) {
                out.push(format!("texture proxy {p:#x} at {b:#x}+{l:#x}"));
            }
        }
        if out.is_empty() { "not GPU-visible".to_string() } else { out.join(", ") }
    }

    /// Guest address of `host` when it lies in a GPU-only title reservation
    /// ([`crate::sys::gpu_only_reservation_of`]): the reservation gets one virtual region in
    /// the guest high window on first use (nothing is imported for it; its page-table entries
    /// are written by `CopyPageMappings*X` remaps). `None` for any other address, or when the
    /// high window is full.
    pub fn virtual_guest_va(&self, host: u64) -> Option<u64> {
        self.virtual_guest_va_range(host, 1)
    }

    /// Range-checked [`Self::virtual_guest_va`].
    fn virtual_guest_va_range(&self, host: u64, byte_len: u64) -> Option<u64> {
        let (base, len) = crate::sys::gpu_only_reservation_of(host as usize)?;
        let need_end = host.checked_add(byte_len.max(1))?;
        if need_end > (base as u64).saturating_add(len as u64) {
            return None;
        }
        // Fast path: read-only lookup avoids taking the exclusive `alias` write lock on every
        // `CopyPageMappings*X` step (Rust 2024 drops the temporary read guard at the end of `if let`
        // before acquiring `self.alias.write()` below).
        if let Some(g) = self.alias.read().unwrap().lookup_virtual(base as u64, len as u64) {
            self.virtual_resolved.fetch_add(1, Ordering::Relaxed);
            return Some(g + (host - base as u64));
        }
        let mut alias = self.alias.write().unwrap();
        let before = alias.regions().len();
        let g = alias.alias_virtual(base as u64, len as u64);
        if alias.regions().len() > before {
            eprintln!(
                "[hamlet-d3d12x] GPU-only reservation host {base:#x}+{len:#x} -> virtual guest region {:#x} (high window, {} pages left)",
                g.unwrap_or(0),
                alias.free_high_pages()
            );
        }
        drop(alias);
        match g {
            Some(g) => {
                self.virtual_resolved.fetch_add(1, Ordering::Relaxed);
                Some(g + (host - base as u64))
            }
            None => None,
        }
    }

    /// `true` when guest address `guest` lies in a virtual region (high window).
    pub fn is_virtual_guest(guest: u64) -> bool {
        guest >> hamlet_vk::page_table::GUEST_PAGE_SHIFT >= hamlet_vk::page_table::HIGH_FIRST as u64
    }

    /// Record and log (bounded to first 32 occurrences) if a high-window guest span
    /// `[gva, gva + byte_len)` crosses a `2 GiB` **Sparse VA Chunk** boundary.
    #[inline]
    pub fn check_high_window_chunk_crossing(
        &self,
        gva: u64,
        host: u64,
        byte_len: u64,
        tag: &'static str,
    ) -> bool {
        if byte_len <= 1 || !Self::is_virtual_guest(gva) {
            return false;
        }
        let end = gva.saturating_add(byte_len - 1);
        let c0 = gva >> hamlet_vk::page_table::SPARSE_CHUNK_SHIFT;
        let c1 = end >> hamlet_vk::page_table::SPARSE_CHUNK_SHIFT;
        if c0 == c1 {
            return false;
        }
        let n = self.high_window_2gib_crossings.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 {
            eprintln!(
                "[hamlet-d3d12x] high-window 2 GiB chunk crossing #{n} ({tag}): gva={gva:#x}+{byte_len:#x} (chunks {c0}..={c1}, host={host:#x})"
            );
        }
        true
    }

    /// Diagnostic check for placed buffers (`CreatePlacedResource` / `CreatePlacedResourceX`):
    /// detects and logs if a buffer placed inside a high-window (`virtual_only`) GPU-only
    /// reservation spans a `2 GiB` **Sparse VA Chunk** boundary.
    pub fn check_placed_buffer_high_window_crossing(&self, host: u64, byte_len: u64) -> bool {
        if host == 0 || byte_len <= 1 {
            return false;
        }
        let existing = {
            let alias = self.alias.read().unwrap_or_else(|p| p.into_inner());
            alias.virtual_region_of(host).and_then(|r| {
                r.contains_host_range(host, byte_len)
                    .then(|| r.guest_base + (host - r.host_base))
            })
        };
        if let Some(gva) = existing {
            return self.check_high_window_chunk_crossing(gva, host, byte_len, "placed_buffer");
        }
        if let Some((res_base, res_len)) = crate::sys::gpu_only_reservation_of(host as usize) {
            let res_base = res_base as u64;
            let res_end = res_base.saturating_add(res_len as u64);
            if let Some(need_end) = host.checked_add(byte_len)
                && need_end <= res_end
            {
                let synth_gva = ((hamlet_vk::page_table::HIGH_FIRST as u64)
                    << hamlet_vk::page_table::GUEST_PAGE_SHIFT)
                    .saturating_add(host - res_base);
                return self.check_high_window_chunk_crossing(
                    synth_gva,
                    host,
                    byte_len,
                    "placed_buffer_unaliased",
                );
            }
        }
        false
    }

    /// Guest alias of `host` only if its range is already aliased (never adopts or aliases).
    pub fn existing_guest_va(&self, host: u64) -> Option<u64> {
        if host == 0 {
            return None;
        }
        self.alias.read().unwrap().translate(host)
    }

    /// Host address behind guest address `guest` (diagnosis; linear in the region count).
    pub fn host_of_guest(&self, guest: u64) -> Option<u64> {
        let a = self.alias.read().unwrap();
        a.regions().iter().find(|r| guest >= r.guest_base && guest - r.guest_base < r.len).map(|r| r.host_base + (guest - r.guest_base))
    }

    /// Snapshot of every alias region (append-only, for the presenter's page table).
    pub fn alias_regions(&self) -> Vec<AliasRegion> {
        self.alias.read().unwrap().regions().to_vec()
    }

    /// Fast user-space check (`O(log N + k)`, zero syscalls) that `[host, host + len)` lies
    /// entirely inside an already-aliased committed (non-virtual) host memory region.
    pub fn is_known_committed_range(&self, host: u64, len: u64) -> bool {
        if host == 0 || len == 0 {
            return false;
        }
        self.alias.read().unwrap().is_known_committed_range(host, len)
    }

    /// All committed guest pages (`>= GUARD_PAGES`) that alias the full 64 KiB host page
    /// `[host_page << 16, (host_page + 1) << 16)`. Used by physical-page-keyed coherent
    /// `VramMirrorPool` mirroring so every alias of a mirrored page points at the same VRAM slot.
    pub fn all_guest_pages_for_host_page(&self, host_page: u64) -> Vec<u32> {
        self.alias.read().unwrap().all_guest_pages_for_host_page(host_page)
    }

    /// Guest VA of `host` when eligible for ReBAR BVH VRAM mirroring (`O(log N + k)` via
    /// `GuestAliasSpace::latest_region_covering`). Returns `watched = true` for region #0 so
    /// the caller can mirror only strictly-interior full 64 KiB pages.
    pub fn bvh_mirror_guest_va(&self, host: u64) -> BvhMirrorLookup {
        if host == 0 {
            return BvhMirrorLookup::NoAlias;
        }
        let alias = self.alias.read().unwrap();
        let Some(r) = alias.latest_region_covering(host) else {
            return BvhMirrorLookup::NoAlias;
        };
        let gva = r.guest_base + (host - r.host_base);
        let page = (gva >> hamlet_vk::page_table::GUEST_PAGE_SHIFT) as u32;
        if page < hamlet_vk::page_table::GUARD_PAGES {
            return BvhMirrorLookup::GuardPage;
        }
        BvhMirrorLookup::Ready { gva, watched: r.watched }
    }

    /// Write a vertex-buffer block for `views` and return its guest address (0 if the slab
    /// is unavailable).
    pub fn write_vb_block(&self, views: &[VertexBufferView; VB_SLOTS]) -> u64 {
        let Some(slab) = &self.vb_slab else { return 0 };
        let off = self.vb_next.fetch_add(VB_BLOCK_BYTES, Ordering::Relaxed) % (slab.len() as u64 / VB_BLOCK_BYTES * VB_BLOCK_BYTES);
        let host = slab.ptr() as u64 + off;
        let mut block = [0u64; VB_SLOTS * 2];
        for (i, v) in views.iter().enumerate() {
            let mut clamped = *v;
            let guest = match self.guest_va_range_clamped(v.buffer_location, v.size_in_bytes as u64, "vb") {
                Some((g, avail)) => {
                    let avail_u32 = avail.min(u32::MAX as u64) as u32;
                    if clamped.size_in_bytes > avail_u32 {
                        let n = self.vb_clamped.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 16 {
                            eprintln!(
                                "[hamlet-d3d12x] clamped oversized VB #{n}: host={:#x} size={:#x} -> {:#x} (stride={})",
                                v.buffer_location, v.size_in_bytes, avail_u32, v.stride_in_bytes
                            );
                        }
                        clamped.size_in_bytes = avail_u32;
                    }
                    self.note_buffer_mirror_range(v.buffer_location, clamped.size_in_bytes.max(1) as u64, true);
                    g
                }
                None => 0,
            };
            let e = vb_entry(guest, &clamped);
            block[2 * i] = e[0];
            block[2 * i + 1] = e[1];
        }
        unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), host as *mut u64, block.len()) };
        self.guest_va(host)
    }

    /// Frontend bindless index of texture resource `key` (allocated on first use; 0 when every
    /// index is taken). Indices of destroyed textures are handed out again
    /// ([`Self::release_texture_index`]).
    pub fn texture_index(&self, key: u64) -> u32 {
        let mut t = self.textures.lock().unwrap();
        if let Some(&i) = t.by_key.get(&key) {
            return i;
        }
        if let Some(&i) = t.uav_by_key.get(&key) {
            return i;
        }
        let index = match t.free.pop() {
            Some(i) => i,
            None => {
                let next = UAV_INDEX_END + t.high_water;
                if next >= hamlet_vk::textures::MAX_SAMPLED_IMAGES {
                    return 0;
                }
                t.high_water += 1;
                next
            }
        };
        t.by_key.insert(key, index);
        index
    }

    /// Index of UAV-capable image `key` (m6 p3j, [`UAV_INDEX_END`]): its storage slot and its
    /// sampled index at once. A key that already has a plain index keeps that one for sampling
    /// and gets a new UAV index (0 when the range is used up).
    pub fn uav_index(&self, key: u64) -> u32 {
        let mut t = self.textures.lock().unwrap();
        if let Some(&i) = t.uav_by_key.get(&key) {
            return i;
        }
        let index = match t.uav_free.pop() {
            Some(i) => i,
            None => {
                let next = hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE + t.uav_high_water;
                if next >= UAV_INDEX_END {
                    return 0;
                }
                t.uav_high_water += 1;
                next
            }
        };
        t.uav_by_key.insert(key, index);
        index
    }

    /// The texture of `key` is gone (its resource was destroyed and the presenter reset slot
    /// `index`): the index can serve another texture (m6 p3g: indices were never reused, so a
    /// run that streamed textures ran out of the 3,840 frontend indices and later views read
    /// the default texture).
    pub fn release_texture_index(&self, key: u64, index: u32) {
        let mut t = self.textures.lock().unwrap();
        if t.by_key.get(&key) == Some(&index) {
            t.by_key.remove(&key);
            t.free.push(index);
            t.recycled += 1;
        } else if t.uav_by_key.get(&key) == Some(&index) {
            t.uav_by_key.remove(&key);
            t.uav_free.push(index);
            t.recycled += 1;
        }
    }

    /// Frontend indices still free (released ones plus the untouched top of the range).
    pub fn free_texture_indices(&self) -> u32 {
        let t = self.textures.lock().unwrap();
        let top = hamlet_vk::textures::MAX_SAMPLED_IMAGES - UAV_INDEX_END - t.high_water;
        top + t.free.len() as u32
    }

    /// Index pressure (m6 p3h, updated p4a): release up to [`EVICT_BATCH`] placed raw views (no
    /// resource to watch) whose view was last created [`EVICT_IDLE_PRESENTS`] or more presents
    /// ago, prioritizing previously-uploaded-then-unmapped (`unloaded`) paged views ahead of live
    /// mapped views, oldest first within each tier. Their slots are reset to the default texture
    /// by the presenter before the indices are reused. One batch at a time.
    pub(crate) fn evict_stale_placed(&self, now: u64) {
        self.evict_placed(now, None);
    }

    fn evict_placed(&self, now: u64, keep: Option<&std::collections::HashSet<u32>>) -> usize {
        let mut ev = self.evicted.lock().unwrap();
        if !ev.is_empty() {
            return 0;
        }
        let mut s = self.sampled.lock().unwrap();
        // Prioritize previously-uploaded paged views whose backing pages were later unmapped
        // (`t.unloaded`, freed via `unmapped_released`) ahead of live mapped or pending views so
        // emergency index-pressure reclamation never evicts visible scene textures first.
        let mut victims: Vec<(bool, u64, u64, u32)> = s
            .by_key
            .values()
            .filter(|t| t.resource.is_none() && now.saturating_sub(t.last_touch) >= EVICT_IDLE_PRESENTS)
            .filter(|t| keep.is_none_or(|k| !k.contains(&t.index)))
            .map(|t| (!t.unloaded, t.last_touch, t.key, t.index))
            .collect();
        victims.sort_unstable();
        victims.truncate(EVICT_BATCH);
        if victims.is_empty() {
            return 0;
        }
        let gone: std::collections::HashSet<u64> = victims.iter().map(|v| v.2).collect();
        for (_, _, key, index) in &victims {
            if let Some(t) = s.by_key.remove(key) {
                s.unindex(*key, t.ptr, t.bytes);
            }
            ev.push((*key, *index));
        }
        s.order.retain(|k| !gone.contains(k));
        s.dirty.retain(|k| !gone.contains(k));
        s.unmapped_dirty.retain(|k| !gone.contains(k));
        for &k in &gone {
            s.unmapped_dirty_set.remove(&k);
        }
        self.evicted_total.fetch_add(victims.len() as u64, Ordering::Relaxed);
        victims.len()
    }

    /// Placed views released under pressure; the caller resets each slot and then calls
    /// [`Self::release_texture_index`].
    pub fn take_evicted(&self) -> Vec<(u64, u32)> {
        std::mem::take(&mut *self.evicted.lock().unwrap())
    }

    /// `(indices in use, indices handed out again so far)`.
    pub fn texture_index_stats(&self) -> (usize, u64) {
        let t = self.textures.lock().unwrap();
        (t.by_key.len(), t.recycled)
    }

    /// Storage slot of UAV image `desc` (allocated on first use; 0 when the slots are
    /// exhausted), queued so the presenter binds the image before the next frame.
    pub fn storage_index(&self, desc: RenderTargetDesc) -> u32 {
        let mut s = self.storage.lock().unwrap();
        if let Some(&i) = s.get(&desc.key) {
            return i;
        }
        // m6 p3j: the storage slot is the image's UAV index, and the image is also bound as a
        // sampled image there (UAV reads go through the sampled array, see `UAV_INDEX_END`).
        let next = self.uav_index(desc.key);
        if next == 0 {
            return 0;
        }
        s.insert(desc.key, next);
        self.pending_storage.lock().unwrap().push((RenderTargetDesc { srv_index: next, ..desc }, next));
        next
    }

    /// Storage slot of volume (3D UAV) texture `key`, allocated on first use from the same
    /// slots as the 2D UAV images (0 when they are exhausted). The image itself is queued with
    /// [`Self::queue_volume`].
    pub fn volume_storage_slot(&self, key: u64) -> u32 {
        let mut s = self.storage.lock().unwrap();
        if let Some(&i) = s.get(&key) {
            return i;
        }
        let next = self.uav_index(key);
        if next == 0 {
            return 0;
        }
        s.insert(key, next);
        next
    }

    /// Queue a volume image for the presenter (created / bound before the next frame).
    pub fn queue_volume(&self, desc: hamlet_vk::VolumeDesc) {
        let mut p = self.pending_volumes.lock().unwrap();
        if !p.contains(&desc) {
            p.push(desc);
        }
        self.volumes_queued.fetch_add(1, Ordering::Relaxed);
    }

    pub fn take_pending_volumes(&self) -> Vec<hamlet_vk::VolumeDesc> {
        std::mem::take(&mut *self.pending_volumes.lock().unwrap())
    }

    pub fn take_pending_storage(&self) -> Vec<(RenderTargetDesc, u32)> {
        std::mem::take(&mut *self.pending_storage.lock().unwrap())
    }

    /// Record render-target / UAV resource `key` at `va` (its views alias that memory).
    pub fn register_target_base(&self, va: u64, key: u64) {
        if va != 0 {
            let mut bases = self.target_bases.lock().unwrap();
            let entry = bases.entry(va).or_default();
            if !entry.contains(&key) {
                entry.push(key);
            }
        }
    }

    pub fn unregister_target_base(&self, va: u64, key: u64) {
        {
            let mut bases = self.target_bases.lock().unwrap();
            if let Some(entry) = bases.get_mut(&va) {
                entry.retain(|&k| k != key);
                if entry.is_empty() {
                    bases.remove(&va);
                }
            }
        }
        // Retire any extra bindless alias slots owned by this resource so a new resource at the
        // same pointer address allocates fresh slots and never reuses stale ones.
        let owned = self.aliases_by_target.lock().unwrap().remove(&key);
        if let Some(list) = owned {
            let now = crate::vk_bridge::present_count();
            let mut aliases = self.target_aliases.lock().unwrap();
            let mut retired = self.retired_aliases.lock().unwrap();
            for (akey, slot, is_uav) in list {
                if aliases.get(&(key, akey)) == Some(&slot) {
                    aliases.remove(&(key, akey));
                }
                retired.push((slot, is_uav, now));
            }
            self.pending_aliases.lock().unwrap().retain(|a| a.key != key);
        }
    }

    /// All live render-target / UAV resources placed at `va`, newest first.
    pub fn targets_at(&self, va: u64) -> Vec<u64> {
        self.target_bases
            .lock()
            .unwrap()
            .get(&va)
            .map(|v| v.iter().rev().copied().collect())
            .unwrap_or_default()
    }

    /// The most recently registered render-target / UAV resource placed at `va`, if any.
    pub fn target_at(&self, va: u64) -> Option<u64> {
        self.target_bases.lock().unwrap().get(&va).and_then(|v| v.last().copied())
    }

    /// Allocate (or look up) a frontend bindless sampled slot for a format-reinterpreted alias
    /// view of target/volume `kind` in `dxgi_format`, queuing it for the presenter on first use.
    pub fn target_alias_index(&self, kind: PendingTargetAliasKind, dxgi_format: u32) -> u32 {
        let akey = match kind {
            PendingTargetAliasKind::Target(_) | PendingTargetAliasKind::Volume(_) => AliasSlotKey::Format(dxgi_format),
            PendingTargetAliasKind::TargetMip { first_mip, mip_count, .. } => {
                AliasSlotKey::FormatMip { dxgi_format, first_mip, mip_count }
            }
            PendingTargetAliasKind::TargetStencil(_) => AliasSlotKey::Stencil,
            PendingTargetAliasKind::TargetMipUav { mip, .. } => AliasSlotKey::MipUav(mip),
        };
        let is_uav = matches!(kind, PendingTargetAliasKind::TargetMipUav { .. });
        let key = match kind {
            PendingTargetAliasKind::Target(d)
            | PendingTargetAliasKind::TargetMip { desc: d, .. }
            | PendingTargetAliasKind::TargetStencil(d)
            | PendingTargetAliasKind::TargetMipUav { desc: d, .. } => d.key,
            PendingTargetAliasKind::Volume(d) => d.key,
        };
        {
            let aliases = self.target_aliases.lock().unwrap();
            if let Some(&slot) = aliases.get(&(key, akey)) {
                return slot;
            }
        }
        let slot = {
            let mut t = self.textures.lock().unwrap();
            if is_uav {
                match t.uav_free.pop() {
                    Some(i) => i,
                    None => {
                        let next = hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE + t.uav_high_water;
                        if next >= UAV_INDEX_END {
                            return 0;
                        }
                        t.uav_high_water += 1;
                        next
                    }
                }
            } else {
                match t.free.pop() {
                    Some(i) => i,
                    None => {
                        let next = UAV_INDEX_END + t.high_water;
                        if next >= hamlet_vk::textures::MAX_SAMPLED_IMAGES {
                            return 0;
                        }
                        t.high_water += 1;
                        next
                    }
                }
            }
        };
        let mut aliases = self.target_aliases.lock().unwrap();
        if let Some(&existing) = aliases.get(&(key, akey)) {
            drop(aliases);
            if is_uav {
                self.release_uav_alias_index(slot);
            } else {
                self.release_alias_index(slot);
            }
            return existing;
        }
        aliases.insert((key, akey), slot);
        drop(aliases);
        self.aliases_by_target.lock().unwrap().entry(key).or_default().push((akey, slot, is_uav));
        self.pending_aliases.lock().unwrap().push(PendingTargetAlias {
            key,
            dxgi_format,
            srv_index: slot,
            kind,
        });
        slot
    }

    /// Allocate (or look up) a `SAMPLED`-only stencil-aspect slot for depth-stencil target `desc`.
    pub fn target_stencil_alias_index(&self, desc: RenderTargetDesc) -> u32 {
        self.target_alias_index(PendingTargetAliasKind::TargetStencil(desc), desc.dxgi_format)
    }

    /// Allocate (or look up) a UAV (sampled + storage) slot for mip `mip` of multi-mip target `desc`.
    pub fn target_mip_uav_index(&self, desc: RenderTargetDesc, mip: u16) -> u32 {
        self.target_alias_index(PendingTargetAliasKind::TargetMipUav { desc, mip }, desc.dxgi_format)
    }

    pub fn take_pending_aliases(&self) -> Vec<PendingTargetAlias> {
        std::mem::take(&mut *self.pending_aliases.lock().unwrap())
    }

    /// Retired alias slots whose owning frame(s) have finished on the GPU: `(slot, is_uav)`.
    pub fn take_due_retired_aliases(&self, now: u64) -> Vec<(u32, bool)> {
        let wait = hamlet_vk::swapchain::FRAMES_IN_FLIGHT as u64 + 1;
        let mut retired = self.retired_aliases.lock().unwrap();
        let mut due = Vec::new();
        retired.retain(|&(slot, is_uav, at)| {
            if now.saturating_sub(at) >= wait {
                due.push((slot, is_uav));
                false
            } else {
                true
            }
        });
        due
    }

    /// Return a reset alias bindless index back to the frontend texture pool.
    pub fn release_alias_index(&self, index: u32) {
        if index >= UAV_INDEX_END && index < hamlet_vk::textures::MAX_SAMPLED_IMAGES {
            let mut t = self.textures.lock().unwrap();
            t.free.push(index);
            t.recycled += 1;
        }
    }

    /// Return a reset per-mip UAV alias bindless index back to the frontend UAV pool.
    pub fn release_uav_alias_index(&self, index: u32) {
        if index >= hamlet_vk::textures::FRONTEND_TEXTURE_INDEX_BASE && index < UAV_INDEX_END {
            let mut t = self.textures.lock().unwrap();
            t.uav_free.push(index);
            t.recycled += 1;
        }
    }

    /// Ask the presenter to create `desc`'s image before the next frame.
    pub fn queue_target(&self, desc: RenderTargetDesc) {
        let mut p = self.pending_targets.lock().unwrap();
        if !p.contains(&desc) {
            p.push(desc);
        }
    }

    pub fn take_pending_targets(&self) -> Vec<RenderTargetDesc> {
        std::mem::take(&mut *self.pending_targets.lock().unwrap())
    }

    /// Diagnostic summary of a tracked sampled texture by key (`probe_tables`).
    pub fn describe_sampled_key(&self, key: u64) -> Option<String> {
        let s = self.sampled.lock().unwrap();
        let t = s.by_key.get(&key)?;
        Some(format!(
            "sampled={}x{}x{} fmt={} mips={} idx={:#x} uploads={} gpu_owned={} failed={} label={}",
            t.width, t.height, t.layers, t.dxgi_format, t.mips, t.index, t.uploads, t.gpu_owned, t.failed, t.label
        ))
    }

    /// O(1), zero-allocation fast path for `CreatePlacedRawShaderResourceViewX`: if `key` is
    /// already tracked with matching `ptr` and `shape_sig`, bump `last_touch` and return
    /// its frontend bindless index without re-running `plan_texture` or allocating a label string.
    pub fn touch_sampled_fast(&self, key: u64, ptr: u64, shape_sig: u64, now: u64) -> Option<u32> {
        let mut s = self.sampled.lock().unwrap_or_else(|e| e.into_inner());
        let old = s.by_key.get_mut(&key)?;
        if old.ptr != ptr || old.shape_sig != shape_sig || old.index == 0 {
            return None;
        }
        // Reserved-page views that have never been uploaded fall through to the slow path so
        // `rt.texsrc.any_mapped` can mark them dirty once pages arrive.
        if old.pages && old.uploads == 0 && !old.dirty && !old.gpu_owned {
            return None;
        }
        let idx = old.index;
        old.last_touch = now;
        let mark_dirty = old.uploads == 0 && !old.dirty && !old.gpu_owned;
        if mark_dirty {
            old.dirty = true;
            old.skip = 0;
        }
        if mark_dirty {
            s.unmapped_dirty_set.remove(&key);
            s.dirty.push(key);
        }
        Some(idx)
    }

    /// Track sampled texture `t` (keyed by `t.key`) and return its frontend bindless index
    /// (0 when the frontend range is exhausted). A key re-registered with a different shape
    /// is re-uploaded on the next check.
    pub fn track_sampled(&self, mut t: SampledTexture) -> u32 {
        t.last_touch = crate::vk_bridge::present_count();
        if self.free_texture_indices() < EVICT_RESERVE {
            self.evict_stale_placed(t.last_touch);
        }
        let index = self.texture_index(t.key);
        if index == 0 {
            return 0;
        }
        t.index = index;
        // Lock order matches `evict_placed`: `evicted` before `sampled`. If another thread
        // queued this key for eviction between `texture_index` and locking `sampled`, cancel
        // the pending eviction so the presenter does not reset and recycle an active slot.
        let mut ev = self.evicted.lock().unwrap();
        ev.retain(|&(k, _)| k != t.key);
        let mut s = self.sampled.lock().unwrap();
        drop(ev);
        // m6 p3m4: an SRV of a resource a GPU copy already fills (created after that copy) binds
        // the presenter's BC image at its slot too.
        if let Some(res) = t.resource {
            let mut bc = self.bc.lock().unwrap();
            let bc = &mut *bc;
            if let Some(e) = bc.by_res.get_mut(&res) {
                t.gpu_owned = true;
                if e.bound.insert(index) {
                    bc.pending.push((e.desc, index));
                    bc.slots_bound += 1;
                }
            }
        }
        match s.by_key.get_mut(&t.key) {
            Some(old) => {
                let same = old.ptr == t.ptr
                    && old.pages == t.pages
                    && old.width == t.width
                    && old.height == t.height
                    && old.mips == t.mips
                    && old.layers == t.layers
                    && old.dxgi_format == t.dxgi_format
                    && old.one_d == t.one_d
                    && old.plan == t.plan;
                if !same {
                    let n = self.shape_replaces.fetch_add(1, Ordering::Relaxed);
                    if n < 12 && crate::vk_bridge::timing_enabled() {
                        eprintln!(
                            "[hamlet-d3d12x] shape-replace #{n} key={:#x} idx={} old=({}x{}x{} m{} fmt={} pages={} 1d={}) new=({}x{}x{} m{} fmt={} pages={} 1d={})",
                            t.key, old.index,
                            old.width, old.height, old.layers, old.mips, old.dxgi_format, old.pages, old.one_d,
                            t.width, t.height, t.layers, t.mips, t.dxgi_format, t.pages, t.one_d
                        );
                    }
                    t.had_frontend_image = old.had_frontend_image || old.uploaded_hash.is_some();
                    s.insert(t);
                } else {
                    old.last_touch = t.last_touch;
                    if t.dirty && old.uploads == 0 && !old.dirty && !old.gpu_owned {
                        old.dirty = true;
                        old.skip = 0;
                        s.unmapped_dirty_set.remove(&t.key);
                        s.dirty.push(t.key);
                    }
                }
            }
            None => s.insert(t),
        }
        index
    }

    /// m6 p3m4: texture resource `res` is filled by GPU copies from now on: returns its
    /// presenter-owned BC image (created on first call; the same shape returns the same image)
    /// and queues every SRV slot of the resource (already created or created later) to be bound
    /// to it.
    pub fn bc_promote(&self, res: u64, dxgi_format: u32, width: u32, height: u32, mips: u32, layers: u32) -> hamlet_vk::BcImageDesc {
        let now = crate::vk_bridge::present_count();
        let mut s = self.sampled.lock().unwrap();
        let mut bc = self.bc.lock().unwrap();
        let bc = &mut *bc;
        if let Some(e) = bc.by_res.get(&res) {
            let d = e.desc;
            if (d.dxgi_format, d.width, d.height, d.mips, d.layers) == (dxgi_format, width, height, mips, layers) {
                return d;
            }
            // Re-shaped under the same pointer: the old image retires, the slots re-bind.
            bc.retired.push((d.key, now));
            bc.pending.retain(|(p, _)| p.key != d.key);
            bc.by_res.remove(&res);
        }
        bc.next_id += 1;
        let desc = hamlet_vk::BcImageDesc { key: bc.next_id, width, height, mips, layers, dxgi_format };
        let mut entry = BcEntry { desc, bound: std::collections::HashSet::new() };
        for t in s.by_key.values_mut().filter(|t| t.resource == Some(res)) {
            t.gpu_owned = true;
            if entry.bound.insert(t.index) {
                bc.pending.push((desc, t.index));
                bc.slots_bound += 1;
            }
        }
        bc.by_res.insert(res, entry);
        bc.promoted += 1;
        desc
    }

    /// The presenter-owned BC image of resource `res`, if GPU copies fill it.
    pub fn bc_desc_of(&self, res: u64) -> Option<hamlet_vk::BcImageDesc> {
        let bc = self.bc.lock().unwrap();
        if bc.by_res.is_empty() {
            return None;
        }
        bc.by_res.get(&res).map(|e| e.desc)
    }

    /// Resource `res` was destroyed: its BC image retires (destroyed once frames in flight are
    /// done) and its sampled slots go back to the default texture and the index pool.
    pub fn bc_destroy(&self, res: u64) {
        if self.bc.lock().unwrap().by_res.is_empty() {
            return;
        }
        let now = crate::vk_bridge::present_count();
        let mut s = self.sampled.lock().unwrap();
        let mut bc = self.bc.lock().unwrap();
        let bc = &mut *bc;
        let Some(e) = bc.by_res.remove(&res) else { return };
        bc.retired.push((e.desc.key, now));
        bc.pending.retain(|(p, _)| p.key != e.desc.key);
        bc.destroyed += 1;
        let keys: Vec<u64> = s.by_key.values().filter(|t| t.resource == Some(res)).map(|t| t.key).collect();
        for k in keys {
            if let Some(t) = s.remove_key(k) {
                bc.gone.push((t.key, t.index));
            }
        }
    }

    /// BC images and slot bindings waiting for the presenter.
    pub fn take_pending_bc(&self) -> Vec<(hamlet_vk::BcImageDesc, u32)> {
        std::mem::take(&mut self.bc.lock().unwrap().pending)
    }

    /// Slots of destroyed BC resources (reset each, then [`Self::release_texture_index`]).
    pub fn take_gone_bc(&self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.bc.lock().unwrap().gone)
    }

    /// Retired BC images whose frames in flight have finished.
    pub fn take_due_retired_bc(&self, now: u64) -> Vec<u64> {
        let wait = hamlet_vk::swapchain::FRAMES_IN_FLIGHT as u64 + 1;
        let mut bc = self.bc.lock().unwrap();
        let mut due = Vec::new();
        bc.retired.retain(|&(id, at)| {
            if now.saturating_sub(at) >= wait {
                due.push(id);
                false
            } else {
                true
            }
        });
        due
    }

    /// `(promoted, destroyed, slots bound, alive)`.
    pub fn bc_stats(&self) -> (u64, u64, u64, usize) {
        let bc = self.bc.lock().unwrap();
        (bc.promoted, bc.destroyed, bc.slots_bound, bc.by_res.len())
    }

    /// Whether any tracked sampled texture overlaps `[addr, addr + len)`.
    pub fn sampled_overlaps(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        !self.sampled.lock().unwrap().keys_overlapping(addr, len).is_empty()
    }

    /// m6 p3la: idle eviction at any index pressure (kept for unit testing; no longer called
    /// periodically from `vk_bridge` because `descriptor_texture_indices()` cannot see
    /// descriptors copied out of `ID3D12DescriptorHeap`s into title GPU memory).
    #[cfg(test)]
    pub(crate) fn evict_idle_unreferenced(&self, now: u64, referenced: &std::collections::HashSet<u32>) -> usize {
        self.evict_placed(now, Some(referenced))
    }

    /// Placed sampled views idle for [`EVICT_IDLE_PRESENTS`] (eviction candidates).
    #[cfg(test)]
    pub(crate) fn idle_placed_count(&self, now: u64) -> usize {
        let s = self.sampled.lock().unwrap();
        s.by_key.values().filter(|t| t.resource.is_none() && now.saturating_sub(t.last_touch) >= EVICT_IDLE_PRESENTS).count()
    }

    /// A write covered `[addr, addr + len)` (a host address, or the reserved GPU VA of a
    /// paged texture): every sampled texture overlapping it is checked on the next present,
    /// ahead of the round-robin and its back-off. Returns the number of textures marked.
    pub fn mark_sampled_dirty(&self, addr: u64, len: u64, via: &'static str) -> usize {
        if len == 0 || addr == 0 {
            return 0;
        }
        let mut s = self.sampled.lock().unwrap();
        if s.by_key.is_empty() {
            return 0;
        }
        // m6 p3la: reverse index instead of a scan of every tracked texture under the lock.
        let mut marked = Vec::new();
        for key in s.keys_overlapping(addr, len) {
            s.unmapped_dirty_set.remove(&key);
            let Some(t) = s.by_key.get_mut(&key) else { continue };
            t.skip = 0;
            t.unreadable_streak = 0;
            if !t.dirty {
                t.dirty = true;
                marked.push((t.key, t.width, t.height, t.dxgi_format));
            }
        }
        let n = marked.len();
        if n > 0 {
            *s.dirty_by_via.entry(via).or_insert(0) += n as u64;
        }
        for (key, w, h, fmt) in marked {
            let c = s.dirty_logged.entry((key, via)).or_insert(0);
            *c += 1;
            if *c <= 4 {
                let c = *c;
                crate::services::diag_log(|| format!("tex-dirty key={key:#x} via={via} {w}x{h} fmt={fmt} write=[{addr:#x}+{len:#x}] n={c}"));
            }
            s.dirty.push(key);
        }
        n
    }

    /// Batched version of [`Self::mark_sampled_dirty`]: takes `self.sampled` once and reuses
    /// `keys_overlapping` with a batch-wide `seen` set across an entire `CopyPageMappingsBatchX`
    /// step list. Only overlapping keys are inserted into `seen` so non-overlapping textures sharing
    /// a 1 MiB bucket with an earlier range are never skipped for a later overlapping range.
    pub fn mark_sampled_dirty_batch(&self, ranges: &[(u64, u64)], via: &'static str) -> usize {
        if ranges.is_empty() {
            return 0;
        }
        let mut s = self.sampled.lock().unwrap();
        if s.by_key.is_empty() {
            return 0;
        }
        let mut seen = std::collections::HashSet::new();
        let mut marked: Vec<(u64, u32, u32, u32, u64, u64)> = Vec::new();
        for &(addr, len) in ranges {
            if len == 0 || addr == 0 {
                continue;
            }
            for key in s.keys_overlapping(addr, len) {
                if !seen.insert(key) {
                    continue;
                }
                s.unmapped_dirty_set.remove(&key);
                let Some(t) = s.by_key.get_mut(&key) else { continue };
                t.skip = 0;
                t.unreadable_streak = 0;
                if !t.dirty {
                    t.dirty = true;
                    marked.push((t.key, t.width, t.height, t.dxgi_format, addr, len));
                }
            }
        }
        let n = marked.len();
        if n > 0 {
            *s.dirty_by_via.entry(via).or_insert(0) += n as u64;
        }
        for (key, w, h, fmt, addr, len) in marked {
            let c = s.dirty_logged.entry((key, via)).or_insert(0);
            *c += 1;
            if *c <= 4 {
                let c = *c;
                crate::services::diag_log(|| format!("tex-dirty key={key:#x} via={via} {w}x{h} fmt={fmt} write=[{addr:#x}+{len:#x}] n={c}"));
            }
            s.dirty.push(key);
        }
        n
    }

    /// Batched pure-unmap notification for `CopyPageMappings*X` / `ClearPageMappingsX`: finds
    /// paged textures overlapping `ranges` and pushes their keys onto `unmapped_dirty` (deduped
    /// via `unmapped_dirty_set`) without enqueueing them onto `s.dirty`.
    pub fn mark_sampled_unmapped_batch(&self, ranges: &[(u64, u64)]) -> usize {
        if ranges.is_empty() {
            return 0;
        }
        let mut s = self.sampled.lock().unwrap_or_else(|e| e.into_inner());
        if s.by_key.is_empty() {
            return 0;
        }
        let mut queued = 0usize;
        for &(addr, len) in ranges {
            if len == 0 || addr == 0 {
                continue;
            }
            for key in s.keys_overlapping(addr, len) {
                if s.by_key.get(&key).is_some_and(|t| t.pages && !t.gpu_owned)
                    && s.unmapped_dirty_set.insert(key)
                {
                    s.unmapped_dirty.push(key);
                    queued += 1;
                }
            }
        }
        queued
    }

    /// Run `f` on the sampled-texture set (the Vulkan bridge's per-present upload pass).
    pub fn with_sampled<R>(&self, f: impl FnOnce(&mut SampledTextures) -> R) -> R {
        f(&mut self.sampled.lock().unwrap())
    }
}

// ---------------------------------------------------------------------------------------------
// Native shaders
// ---------------------------------------------------------------------------------------------

/// Raw RDNA 2 VS + PS code of a pipeline and its fixed-function state.
#[derive(Debug, Clone)]
pub struct NativeProgram {
    /// Raw `(vs, ps)` bytecode; cleared by [`Self::release_bytecode`] once the compiled SPIR-V
    /// pair is persisted in `spirv_disk`, while all precomputed hashes/flags stay intact for
    /// derived PSOs and cache lookups.
    blobs: Arc<Mutex<Option<(Vec<u8>, Vec<u8>)>>>,
    pub vs_hash: u64,
    pub ps_hash: u64,
    pub vs_uses_getpc: bool,
    pub ps_uses_getpc: bool,
    pub has_ps: bool,
    vs_len: usize,
    ps_len: usize,
    pub state: GraphicsState,
    /// Host addresses the VS / PS code was read from (0 = unknown). Translated to guest VAs
    /// for `s_getpc_b64` ([`hamlet_ir::CompileOptions::code_va`]).
    pub vs_host: u64,
    pub ps_host: u64,
    /// RDNA 2 NGG primitive shader: `vs` holds the merged GS (`MeshEXT`) code and `ps` may be
    /// empty (depth-only passes). `ngg_rsrc` = GS `PGM_RSRC1/2` from the packet.
    pub mesh: bool,
    pub ngg_rsrc: (u32, u32),
    /// Pixel stage `SPI_PS_INPUT_ENA` from the packet (m6 p3i; 0 = unknown, compiled as the
    /// intro default `PERSP_CENTER`): which system values the hardware preloads into the PS's
    /// first VGPRs, e.g. the fixed-point pixel position the deferred-lighting PS reads from v1.
    pub ps_input_ena: u32,
    /// Pixel stage `SPI_PS_IN_CONTROL.PS_W32_EN` (bit 15) from the hardware graphics packet
    /// (`Some(true)` = Wave32, `Some(false)` = Wave64, `None` = stream/classic or depth-only
    /// PSO, keeping the single-lane heuristic fallback).
    pub ps_wave32: Option<bool>,
    /// Pixel stage `SPI_SHADER_COL_FORMAT` (4 bits per MRT; `0` when all nibbles use default
    /// `FP16`/`32_R`/`32_GR`/`32_ABGR` decoding; m6 p3m14b C4).
    pub ps_col_format: u32,
    /// Pixel stage `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8; m6 p3m14b C5).
    pub ps_mask_export: bool,
    /// Depth bias of the D3D12 rasterizer desc the PSO was created or derived with
    /// ([`rasterizer_depth_bias`]; `None` = no such desc, e.g. a deserialized packet). Recorded
    /// as dynamic state when the PSO is bound (m6 p3m12). Not part of the recipe key: the
    /// pipeline only carries the enable ([`GraphicsState::depth_bias`]).
    pub desc_bias: Option<[f32; 3]>,
    /// PSO sample mask (`0xFFFF_FFFF` default; set by classic desc, stream subobject 9, or
    /// derived desc type 3; m6 p3m14a Z6).
    pub sample_mask: u32,
    /// Packet `CB_SHADER_MASK` (when present in a real packet) so derived blend-desc overrides
    /// still respect shader export channel masks (m6 p3m14a Z5).
    pub cb_shader_mask: Option<u32>,
    /// `true` if a derived desc of unknown type 5 was applied to this PSO (m6 p3m14a Part B.1).
    pub has_derived_type5: bool,
}

impl NativeProgram {
    pub fn new(vs: Vec<u8>, ps: Vec<u8>, state: GraphicsState) -> Self {
        let has_ps = !ps.is_empty();
        let ps_hash = if has_ps { fnv1a64(&ps) } else { 0 };
        let vs_uses_getpc = uses_getpc(&vs);
        let ps_uses_getpc = has_ps && uses_getpc(&ps);
        let vs_len = vs.len();
        let ps_len = ps.len();
        Self {
            vs_hash: fnv1a64(&vs),
            ps_hash,
            vs_uses_getpc,
            ps_uses_getpc,
            has_ps,
            vs_len,
            ps_len,
            blobs: Arc::new(Mutex::new(Some((vs, ps)))),
            state,
            vs_host: 0,
            ps_host: 0,
            mesh: false,
            ngg_rsrc: (0, 0),
            ps_input_ena: 0,
            ps_wave32: None,
            ps_col_format: 0,
            ps_mask_export: false,
            desc_bias: None,
            sample_mask: u32::MAX,
            cb_shader_mask: None,
            has_derived_type5: false,
        }
    }

    /// Drop the raw RDNA bytecode buffers once the compiled SPIR-V pair is backed on disk.
    pub fn release_bytecode(&self) {
        *self.blobs.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Borrow `(vs, ps)` bytecode if it has not yet been released.
    pub fn with_bytecode<R>(&self, f: impl FnOnce(&[u8], &[u8]) -> R) -> Option<R> {
        let guard = self.blobs.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_ref().map(|(vs, ps)| f(vs, ps))
    }

    pub fn vs_len(&self) -> usize {
        self.vs_len
    }

    pub fn ps_len(&self) -> usize {
        self.ps_len
    }

    /// Attach the PSO sample mask.
    pub fn with_sample_mask(mut self, mask: u32) -> Self {
        self.sample_mask = mask;
        self
    }

    /// Attach the packet's `CB_SHADER_MASK`.
    pub fn with_cb_shader_mask(mut self, mask: Option<u32>) -> Self {
        self.cb_shader_mask = mask;
        self
    }

    /// Attach the depth bias of the PSO's rasterizer desc.
    pub fn with_desc_bias(mut self, bias: Option<[f32; 3]>) -> Self {
        self.desc_bias = bias;
        self
    }

    /// Attach the packet's `SPI_PS_INPUT_ENA` (0 keeps the default).
    pub fn with_ps_input_ena(mut self, ena: u32) -> Self {
        self.ps_input_ena = ena & 0xFFFF;
        self
    }

    /// Attach the packet's `SPI_PS_IN_CONTROL.PS_W32_EN` (`None` keeps heuristic fallback).
    pub fn with_ps_wave32(mut self, ps_wave32: Option<bool>) -> Self {
        self.ps_wave32 = ps_wave32;
        self
    }

    /// Attach the packet's `SPI_SHADER_COL_FORMAT` (normalized to `0` when standard FP16/32).
    pub fn with_ps_col_format(mut self, ps_col_format: u32) -> Self {
        self.ps_col_format = if hamlet_ir::col_format_needs_special_export(ps_col_format) { ps_col_format } else { 0 };
        self
    }

    /// Attach `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8).
    pub fn with_ps_mask_export(mut self, ps_mask_export: bool) -> Self {
        self.ps_mask_export = ps_mask_export;
        self
    }

    /// An NGG program (`gs` code, optional `ps` code) with the packet's GS registers.
    pub fn new_mesh(gs: Vec<u8>, ps: Vec<u8>, state: GraphicsState, rsrc: (u32, u32)) -> Self {
        let mut p = Self::new(gs, ps, state);
        if !p.has_ps {
            p.ps_hash = 0;
        }
        p.mesh = true;
        p.ngg_rsrc = rsrc;
        p
    }

    pub fn with_code_hosts(mut self, vs_host: u64, ps_host: u64) -> Self {
        self.vs_host = vs_host;
        self.ps_host = ps_host;
        self
    }
}

/// On-disk SPIR-V cache key for `prog`, matching [`CompileCache::get_or_compile`].
/// `None` when either stage is a `HAMLET_PIXEL_PRINTF` probe hash.
pub fn graphics_disk_key(prog: &NativeProgram, vs_va: Option<u64>, ps_va: Option<u64>) -> Option<crate::spirv_disk::Key> {
    if crate::native_compile::is_probe_hash(prog.vs_hash) || crate::native_compile::is_probe_hash(prog.ps_hash) {
        return None;
    }
    let vs_va = vs_va.filter(|&v| v != 0 && prog.vs_uses_getpc);
    let ps_va = ps_va.filter(|&v| v != 0 && prog.ps_uses_getpc);
    let salt = ps_compile_salt(prog.ps_input_ena, prog.ps_wave32, prog.ps_col_format, prog.ps_mask_export);
    let kind = if prog.mesh { crate::spirv_disk::KIND_MESH } else { crate::spirv_disk::KIND_GRAPHICS };
    let va_word = |v: Option<u64>, rsrc: u32| if prog.mesh { v.unwrap_or(0) ^ ((rsrc as u64) << 32) } else { v.unwrap_or(0) };
    Some((kind, [prog.vs_hash, prog.ps_hash, va_word(vs_va, prog.ngg_rsrc.0), va_word(ps_va, prog.ngg_rsrc.1) ^ salt]))
}

/// `true` when `code` contains an `s_getpc_b64` encoding (SOP1 op 0x1F), so its compile needs
/// the code VA. Data words after `s_endpgm` can match too; that only passes a VA it ignores.
pub fn uses_getpc(code: &[u8]) -> bool {
    code.chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xFF80_FF00 == 0xBE80_1F00)
}

/// Byte offset of `needle` inside `hay` (the native code inside its DXBC container).
pub fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

#[derive(Debug)]
struct ComputeBlobs {
    cs: Vec<u8>,
    packet: Vec<u8>,
    metadata: Vec<u8>,
    cs_metadata: Vec<u8>,
}

/// Raw RDNA 2 compute program of a deserialized compute pipeline plus the blobs its dispatch
/// registers come from.
#[derive(Debug, Clone)]
pub struct NativeCompute {
    blobs: Arc<Mutex<Option<ComputeBlobs>>>,
    pub cs_hash: u64,
    pub cs_uses_getpc: bool,
    cs_len: usize,
    cached_regs: Option<ComputeRegs>,
    pub(crate) recipe_key: u64,
    /// Host address the CS code was read from (0 = unknown), see [`NativeProgram::vs_host`].
    pub cs_host: u64,
}

impl NativeCompute {
    pub fn new(cs: Vec<u8>, packet: Vec<u8>, metadata: Vec<u8>, cs_metadata: Vec<u8>) -> Self {
        let cs = crate::fetch::diag_patch(cs);
        let cs_hash = fnv1a64(&cs);
        let cs_uses_getpc = uses_getpc(&cs);
        let cs_len = cs.len();
        let recipe_key = crate::recipes::compute_key_raw(cs_hash, &packet);
        let cached_regs = ComputeRegs::from_packet(&packet).map(|mut regs| {
            if let Some((old_w32, b32, b64)) = regs.resolve_wave32_with_code(&cs) {
                static LOGGED: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> = std::sync::OnceLock::new();
                let first = LOGGED.get_or_init(Default::default).lock().unwrap().insert(cs_hash);
                if first {
                    eprintln!(
                        "[hamlet-d3d12x] compute wave override cs={cs_hash:016x}: packet=wave{} -> code=wave{} (exec_b32={b32} exec_b64={b64})",
                        if old_w32 { 32 } else { 64 },
                        if regs.wave32 { 32 } else { 64 },
                    );
                }
                crate::hwstate::note(|| {
                    format!(
                        "compute wave override cs={cs_hash:016x} packet=wave{} code=wave{} b32={b32} b64={b64}",
                        if old_w32 { 32 } else { 64 },
                        if regs.wave32 { 32 } else { 64 },
                    )
                });
            }
            regs
        });
        Self {
            cs_host: 0,
            cs_hash,
            cs_uses_getpc,
            cs_len,
            cached_regs,
            recipe_key,
            blobs: Arc::new(Mutex::new(Some(ComputeBlobs { cs, packet, metadata, cs_metadata }))),
        }
    }

    /// Drop raw RDNA bytecode and metadata blobs once the compiled SPIR-V is persisted on disk.
    pub fn release_bytecode(&self) {
        *self.blobs.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Borrow `(cs, packet, metadata, cs_metadata)` if not yet released.
    pub fn with_blobs<R>(&self, f: impl FnOnce(&[u8], &[u8], &[u8], &[u8]) -> R) -> Option<R> {
        let guard = self.blobs.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_ref().map(|b| f(&b.cs, &b.packet, &b.metadata, &b.cs_metadata))
    }

    pub fn cs_len(&self) -> usize {
        self.cs_len
    }

    /// Dispatch registers from the 28-byte deserialized compute packet, with single-width
    /// EXEC code signature overriding a conflicting packet wave-size flag (precomputed at load).
    pub fn regs(&self) -> Option<ComputeRegs> {
        self.cached_regs
    }
}

enum CachedSpirv {
    Strong(Arc<Vec<u32>>),
    Weak(std::sync::Weak<Vec<u32>>),
}

impl CachedSpirv {
    fn upgrade(&self) -> Option<Arc<Vec<u32>>> {
        match self {
            Self::Strong(a) => Some(Arc::clone(a)),
            Self::Weak(w) => w.upgrade(),
        }
    }

    fn store(arc: &Arc<Vec<u32>>, disk_backed: bool) -> Self {
        if disk_backed {
            Self::Weak(Arc::downgrade(arc))
        } else {
            Self::Strong(Arc::clone(arc))
        }
    }
}

/// A compiled compute program shared by every PSO that uses it, with the
/// `requiredSubgroupSize` its pipeline must request.
#[derive(Debug, Clone)]
pub struct CompiledCompute {
    pub spirv: Arc<Vec<u32>>,
    pub subgroup_size: u32,
}

impl From<ComputeSpirv> for CompiledCompute {
    fn from(c: ComputeSpirv) -> Self {
        Self { spirv: Arc::new(c.spirv), subgroup_size: c.subgroup_size }
    }
}

impl CompiledCompute {
    fn cache_slot(r: &Result<Self, String>, disk_backed: bool) -> Result<(CachedSpirv, u32), String> {
        r.as_ref().map(|c| (CachedSpirv::store(&c.spirv, disk_backed), c.subgroup_size)).map_err(|e| e.clone())
    }
}

/// Compute compile results by `(cs hash, registers, code_va, codegen_variant)`.
#[derive(Default)]
pub struct ComputeCompileCache {
    map: Mutex<HashMap<(u64, ComputeRegs, Option<u64>, u64), Result<(CachedSpirv, u32), String>>>,
    pub compiles: AtomicU64,
    pub failures: AtomicU64,
    /// Compiles that were given a code VA (the code contains `s_getpc_b64`).
    pub with_code_va: AtomicU64,
    /// Results read from the on-disk SPIR-V cache instead of compiling.
    pub disk_hits: AtomicU64,
}

impl ComputeCompileCache {
    /// `code_va`: guest VA of the code; only used (and only part of the key) when the code
    /// contains `s_getpc_b64`.
    pub fn get_or_compile(&self, prog: &NativeCompute, regs: &ComputeRegs, code_va: Option<u64>) -> Result<Arc<Vec<u32>>, String> {
        self.get_or_compile_compute(prog, regs, code_va, hamlet_spv::sparse_va_enabled()).map(|c| c.spirv)
    }

    /// [`Self::get_or_compile`] pinned to an explicit `sparse_va` snapshot (so concurrent mode
    /// switches cannot mix codegen mode, cache key, or on-disk `spirv_disk` pack ID), with the
    /// subgroup size the pipeline must request (persisted in the on-disk record, so a disk hit
    /// returns the compiled value).
    pub fn get_or_compile_compute(
        &self,
        prog: &NativeCompute,
        regs: &ComputeRegs,
        code_va: Option<u64>,
        sparse_va: bool,
    ) -> Result<CompiledCompute, String> {
        let code_va = code_va.filter(|&v| v != 0 && prog.cs_uses_getpc);
        let variant = hamlet_spv::codegen_variant_for_sparse_va(sparse_va);
        let pack_id = crate::spirv_disk::compiler_id_for_variant(variant);
        let key = (prog.cs_hash, *regs, code_va, variant);
        if let Some(entry) = self.map.lock().unwrap().get(&key) {
            match entry {
                Ok((c, subgroup_size)) => {
                    if let Some(spirv) = c.upgrade() {
                        return Ok(CompiledCompute { spirv, subgroup_size: *subgroup_size });
                    }
                }
                Err(e) => return Err(e.clone()),
            }
        }
        let disk_key = (
            crate::spirv_disk::KIND_COMPUTE,
            [
                prog.cs_hash,
                ((regs.rsrc1 as u64) << 32) | regs.rsrc2 as u64,
                regs.threads[0] as u64
                    | (regs.threads[1] as u64) << 21
                    | (regs.threads[2] as u64) << 42
                    | (regs.wave32 as u64) << 63,
                code_va.unwrap_or(0),
            ],
        );
        // `HAMLET_PIXEL_PRINTF`: the probed shader's module differs from the cached one, so it
        // neither reads nor writes the pack (every other shader is unaffected).
        let probed = crate::native_compile::is_probe_hash(prog.cs_hash);
        let disk_backed = !probed && crate::spirv_disk::is_readable_for_compiler_id(pack_id);
        let hit = if probed { None } else { crate::spirv_disk::lookup_for_compiler_id(pack_id, &disk_key) };
        if let Some(e) = hit {
            self.disk_hits.fetch_add(1, Ordering::Relaxed);
            let r = e.and_then(crate::spirv_disk::Record::into_compute).map(CompiledCompute::from);
            self.map.lock().unwrap().insert(key, CompiledCompute::cache_slot(&r, disk_backed));
            return r;
        }
        self.compiles.fetch_add(1, Ordering::Relaxed);
        if code_va.is_some() {
            self.with_code_va.fetch_add(1, Ordering::Relaxed);
        }
        let r = prog
            .with_blobs(|cs, _, _, _| crate::native_compile::compile_native_compute_spirv(cs, regs, code_va, Some(sparse_va)))
            .unwrap_or_else(|| Err("compute bytecode released".to_string()));
        if !probed {
            crate::spirv_disk::store_for_compiler_id(pack_id, disk_key, &r.as_ref().map(crate::spirv_disk::Record::of_compute).map_err(|e| e.clone()));
        }
        let r = r.map(CompiledCompute::from);
        if let Err(e) = &r {
            self.failures.fetch_add(1, Ordering::Relaxed);
            eprintln!("[hamlet-d3d12x] native compute shader {:016x} skipped: {e}", prog.cs_hash);
        }
        self.map.lock().unwrap().insert(key, CompiledCompute::cache_slot(&r, disk_backed));
        r
    }

    /// Drop cached entries belonging to any codegen variant other than `keep_variant`.
    pub fn purge_other_variants(&self, keep_variant: u64) -> usize {
        let mut map = self.map.lock().unwrap();
        let before = map.len();
        map.retain(|k, _| k.3 == keep_variant);
        before - map.len()
    }
}

/// Where the compute root arguments sit in the user SGPRs: the last `root_dwords` of the
/// `user_sgpr_count` (measured: the dispatched shaders read their descriptor table from the
/// last user SGPR, s5 of 6; captured boot shaders read it from s4 of 5). `None` when they do
/// not fit.
pub fn compute_root_base(user_sgpr_count: u32, root_dwords: u32) -> Option<u32> {
    user_sgpr_count.checked_sub(root_dwords)
}

/// `SPI_PS_INPUT_ENA` a pixel stage is compiled with (m6 p3i): the packet's value, or the intro
/// default `PERSP_CENTER` (0x2) when unknown.
pub fn effective_ps_input_ena(ena: u32) -> u32 {
    match ena & 0xFFFF {
        0 => 0x2,
        e => e,
    }
}

/// Cache-key salt of a pixel stage's `SPI_PS_INPUT_ENA`: 0 for the default (existing SPIR-V
/// records keep their keys), a mixed non-zero word otherwise.
pub fn ps_input_salt(ena: u32) -> u64 {
    match effective_ps_input_ena(ena) {
        0x2 => 0,
        e => (e as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
    }
}

/// Cache-key salt combining `SPI_PS_INPUT_ENA`, explicit hardware `PS_W32_EN`,
/// `SPI_SHADER_COL_FORMAT` (C4, non-zero only when special), and `MASK_EXPORT_ENABLE` (C5).
/// Unchanged shaders (`ps_col_format == 0 && !ps_mask_export`) produce the exact same salt.
pub fn ps_compile_salt(ena: u32, ps_wave32: Option<bool>, ps_col_format: u32, ps_mask_export: bool) -> u64 {
    let base = ps_input_salt(ena);
    let mut salt = match ps_wave32 {
        None => base,
        Some(false) => base ^ 0x243F_6A88_85A3_08D3,
        Some(true) => base ^ 0x1319_8A2E_0370_7344,
    };
    if ps_col_format != 0 && hamlet_ir::col_format_needs_special_export(ps_col_format) {
        salt ^= (ps_col_format as u64).wrapping_mul(0xA409_3822_299F_31D0) | 1;
    }
    if ps_mask_export {
        salt ^= 0x082E_FA98_EC4E_6C89;
    }
    salt
}

/// Counts of unique pixel shaders where hardware `SPI_PS_IN_CONTROL.PS_W32_EN` disagreed with
/// the legacy single-lane code heuristic: `[flipped_to_wave32, flipped_to_wave64]`.
pub static PS_W32_DISAGREEMENTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn note_ps_w32_disagreement(ps_hash: u64, mesh: bool, hw_w32: bool, heur_w32: bool) {
    static SEEN: std::sync::OnceLock<Mutex<std::collections::HashSet<(u64, bool)>>> = std::sync::OnceLock::new();
    let first = SEEN.get_or_init(Default::default).lock().unwrap().insert((ps_hash, hw_w32));
    if first {
        PS_W32_DISAGREEMENTS[usize::from(!hw_w32)].fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "[hamlet-d3d12x] PS_W32_EN flip ps={ps_hash:016x}: hw=wave{} heuristic=wave{} mesh={mesh}",
            if hw_w32 { 32 } else { 64 },
            if heur_w32 { 32 } else { 64 },
        );
    }
    crate::hwstate::note(|| {
        format!(
            "ps_w32_disagreement hw=wave{} heuristic=wave{} mesh={mesh}",
            if hw_w32 { 32 } else { 64 },
            if heur_w32 { 32 } else { 64 },
        )
    });
}

/// Compile a graphics (VS + optional PS) or NGG (GS as mesh + optional PS) program (m6 p3i / p3m13b):
/// obeys explicit hardware `SPI_PS_IN_CONTROL.PS_W32_EN` when present (`Some`), keeping the
/// single-lane heuristic fallback when `None` (stream/classic PSOs).
#[allow(clippy::too_many_arguments)]
pub fn compile_program(
    vs: &[u8],
    ps: &[u8],
    mesh: bool,
    ngg_rsrc: (u32, u32),
    vs_va: Option<u64>,
    ps_va: Option<u64>,
    ps_input_ena: u32,
    ps_wave32: Option<bool>,
    ps_col_format: u32,
    ps_mask_export: bool,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    compile_program_spirv(
        vs,
        ps,
        mesh,
        ngg_rsrc,
        vs_va,
        ps_va,
        ps_input_ena,
        ps_wave32,
        ps_col_format,
        ps_mask_export,
        None,
    )
    .map(ProgramSpirv::into_pair)
}

/// [`compile_program`] pinned to an explicit per-job `sparse_va` snapshot (so both VS/Mesh and PS
/// stages always compile under the exact same VA lowering mode), with the first stage's subgroup
/// size.
#[allow(clippy::too_many_arguments)]
pub fn compile_program_spirv(
    vs: &[u8],
    ps: &[u8],
    mesh: bool,
    ngg_rsrc: (u32, u32),
    vs_va: Option<u64>,
    ps_va: Option<u64>,
    ps_input_ena: u32,
    ps_wave32: Option<bool>,
    ps_col_format: u32,
    ps_mask_export: bool,
    sparse_va: Option<bool>,
) -> Result<ProgramSpirv, String> {
    use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
    let ena = effective_ps_input_ena(ps_input_ena);
    let col_fmt = if hamlet_ir::col_format_needs_special_export(ps_col_format) { ps_col_format } else { 0 };
    if ena == 0x2 && ps_wave32.is_none() && col_fmt == 0 && !ps_mask_export {
        return if mesh {
            crate::native_compile::compile_native_mesh_spirv(vs, ps, ngg_rsrc, vs_va, ps_va, sparse_va)
        } else {
            crate::native_compile::compile_native_pair_spirv(vs, ps, vs_va, ps_va, sparse_va)
        };
    }
    let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let vs_w = words(vs);
    let ps_w = if ps.is_empty() { Vec::new() } else { words(ps) };
    let f16_params = if ps_w.is_empty() { Default::default() } else { hamlet_ir::compute_f16_params(&vs_w, &ps_w) };
    let first = if mesh {
        let (r1, r2) = if ngg_rsrc == (0, 0) { NGG_DEFAULT_RSRC } else { ngg_rsrc };
        let o = CompileOptions {
            local_size: [hamlet_ir::MESH_LOCAL_SIZE, 1, 1],
            abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, r1, r2, false)),
            use_page_table: true,
            lds_bytes: NGG_LDS_BYTES,
            code_va: vs_va,
            f16_params: f16_params.clone(),
            sparse_va,
            ..Default::default()
        };
        hamlet_spv::compile_rdna_to_spirv(&vs_w, &o).map_err(|e| format!("GS(mesh): {e}"))?
    } else {
        let o = CompileOptions {
            abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Vertex, 0, USER_SGPRS << 1, false)),
            use_page_table: true,
            code_va: vs_va,
            f16_params: f16_params.clone(),
            sparse_va,
            ..Default::default()
        };
        let o = CompileOptions { probe: crate::native_compile::probe_for(vs), ..o };
        hamlet_spv::compile_rdna_to_spirv(&vs_w, &o).map_err(|e| format!("VS: {e}"))?
    };
    let pixel = if ps_w.is_empty() {
        Vec::new()
    } else {
        let mut abi = ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, USER_SGPRS << 1, false)
            .with_ps_input_ena(ena)
            .with_explicit_wave32(ps_wave32)
            .with_ps_col_format(col_fmt)
            .with_ps_mask_export(ps_mask_export);
        if mesh {
            abi = abi.with_user_sgpr_base(hamlet_ir::MESH_PS_USER_SGPR_BASE);
        }
        let o = CompileOptions { abi: Some(abi), use_page_table: true, code_va: ps_va, f16_params, sparse_va, ..Default::default() };
        let o = CompileOptions { probe: if mesh { crate::native_compile::probe_for(ps) } else { crate::native_compile::probe_for_pair(vs, ps) }, ..o };
        let compiled = hamlet_spv::compile_rdna_to_spirv(&ps_w, &o).map_err(|e| format!("PS: {e}"))?;
        if let Some((hw_w32, heur_w32)) = compiled.ps_w32_disagreement {
            note_ps_w32_disagreement(fnv1a64(ps), mesh, hw_w32, heur_w32);
        }
        compiled.spirv
    };
    Ok(ProgramSpirv { first: first.spirv, pixel, subgroup_size: first.subgroup_size })
}
/// The two modules of a compiled program, shared by every PSO and pipeline that uses them.
pub type CompiledPair = (Arc<Vec<u32>>, Arc<Vec<u32>>);

/// The `MeshEXT` stage of an NGG program lowered by `hamlet-spv`: [`hamlet_ir::MESH_LOCAL_SIZE`]
/// wide, requesting `subgroup_size` (`hamlet_spv::CompiledShader::subgroup_size`).
pub const fn ngg_mesh_stage(subgroup_size: u32) -> hamlet_vk::MeshStage {
    hamlet_vk::MeshStage { local_x: hamlet_ir::MESH_LOCAL_SIZE, subgroup_size }
}

/// An NGG mesh stage as `hamlet-spv` lowers every Mesh GS ([`hamlet_spv::MESH_SUBGROUP_SIZE`]),
/// for callers registering SPIR-V directly instead of a compiled artifact.
pub const NGG_MESH: hamlet_vk::MeshStage = ngg_mesh_stage(hamlet_spv::MESH_SUBGROUP_SIZE);

/// First stage of a compiled program: the NGG mesh stage requesting `subgroup_size`, or a
/// vertex stage.
pub const fn first_stage(mesh: bool, subgroup_size: u32) -> hamlet_vk::FirstStage {
    if mesh { hamlet_vk::FirstStage::Mesh(ngg_mesh_stage(subgroup_size)) } else { hamlet_vk::FirstStage::Vertex }
}

/// A compiled graphics or NGG program with the `requiredSubgroupSize` of its first stage
/// (the mesh stage of an NGG program; 0 for a vertex stage).
#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub pair: CompiledPair,
    pub subgroup_size: u32,
}

impl From<ProgramSpirv> for CompiledProgram {
    fn from(p: ProgramSpirv) -> Self {
        Self { pair: (Arc::new(p.first), Arc::new(p.pixel)), subgroup_size: p.subgroup_size }
    }
}

impl CompiledProgram {
    fn cache_slot(r: &Result<Self, String>, disk_backed: bool) -> Result<(CachedSpirv, CachedSpirv, u32), String> {
        r.as_ref()
            .map(|c| (CachedSpirv::store(&c.pair.0, disk_backed), CachedSpirv::store(&c.pair.1, disk_backed), c.subgroup_size))
            .map_err(|e| e.clone())
    }
}

/// Compile results by `(vs hash, ps hash ^ salt, vs_va, ps_va, codegen_variant)`: identical
/// shaders compile once per codegen variant (isolating sparse VA vs legacy PT modules).
#[derive(Default)]
pub struct CompileCache {
    map: Mutex<HashMap<(u64, u64, Option<u64>, Option<u64>, u64), Result<(CachedSpirv, CachedSpirv, u32), String>>>,
    pub compiles: AtomicU64,
    pub with_code_va: AtomicU64,
    /// Results read from the on-disk SPIR-V cache instead of compiling.
    pub disk_hits: AtomicU64,
    /// NGG (mesh) programs compiled / failed.
    pub mesh_compiles: AtomicU64,
    pub mesh_failures: AtomicU64,
}

impl CompileCache {
    /// `vs_va` / `ps_va`: guest code VAs, used (and keyed) only for code with `s_getpc_b64`.
    pub fn get_or_compile(&self, prog: &NativeProgram, vs_va: Option<u64>, ps_va: Option<u64>) -> Result<CompiledPair, String> {
        self.get_or_compile_program(prog, vs_va, ps_va, hamlet_spv::sparse_va_enabled()).map(|c| c.pair)
    }

    /// [`Self::get_or_compile`] pinned to an explicit `sparse_va` snapshot (so concurrent mode
    /// switches cannot mix VS/PS lowering modes, cache keys, or on-disk `spirv_disk` pack IDs),
    /// with the first stage's subgroup size (persisted in the on-disk record, so a disk hit
    /// returns the compiled value).
    pub fn get_or_compile_program(
        &self,
        prog: &NativeProgram,
        vs_va: Option<u64>,
        ps_va: Option<u64>,
        sparse_va: bool,
    ) -> Result<CompiledProgram, String> {
        let vs_va = vs_va.filter(|&v| v != 0 && prog.vs_uses_getpc);
        let ps_va = ps_va.filter(|&v| v != 0 && prog.ps_uses_getpc);
        let salt = ps_compile_salt(prog.ps_input_ena, prog.ps_wave32, prog.ps_col_format, prog.ps_mask_export);
        let variant = hamlet_spv::codegen_variant_for_sparse_va(sparse_va);
        let pack_id = crate::spirv_disk::compiler_id_for_variant(variant);
        let key = (prog.vs_hash, prog.ps_hash ^ salt, vs_va, ps_va, variant);
        if let Some(entry) = self.map.lock().unwrap().get(&key) {
            match entry {
                Ok((v, p, subgroup_size)) => {
                    if let (Some(va), Some(pa)) = (v.upgrade(), p.upgrade()) {
                        return Ok(CompiledProgram { pair: (va, pa), subgroup_size: *subgroup_size });
                    }
                }
                Err(e) => return Err(e.clone()),
            }
        }
        let disk_key = graphics_disk_key(prog, vs_va, ps_va);
        let disk_backed = disk_key.is_some() && crate::spirv_disk::is_readable_for_compiler_id(pack_id);
        let hit = disk_key
            .as_ref()
            .and_then(|dk| crate::spirv_disk::lookup_for_compiler_id(pack_id, dk));
        if let Some(e) = hit {
            self.disk_hits.fetch_add(1, Ordering::Relaxed);
            let r = e.and_then(crate::spirv_disk::Record::into_program).map(CompiledProgram::from);
            self.map.lock().unwrap().insert(key, CompiledProgram::cache_slot(&r, disk_backed));
            return r;
        }
        self.compiles.fetch_add(1, Ordering::Relaxed);
        if vs_va.is_some() || ps_va.is_some() {
            self.with_code_va.fetch_add(1, Ordering::Relaxed);
        }
        if prog.mesh {
            self.mesh_compiles.fetch_add(1, Ordering::Relaxed);
        }
        let r = prog
            .with_bytecode(|vs, ps| {
                compile_program_spirv(
                    vs,
                    ps,
                    prog.mesh,
                    prog.ngg_rsrc,
                    vs_va,
                    ps_va,
                    prog.ps_input_ena,
                    prog.ps_wave32,
                    prog.ps_col_format,
                    prog.ps_mask_export,
                    Some(sparse_va),
                )
            })
            .unwrap_or_else(|| Err("graphics bytecode released".to_string()));
        if prog.mesh && r.is_err() {
            self.mesh_failures.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(dk) = disk_key {
            crate::spirv_disk::store_for_compiler_id(pack_id, dk, &r.as_ref().map(crate::spirv_disk::Record::of_program).map_err(|e| e.clone()));
        }
        let r = r.map(CompiledProgram::from);
        if let Err(e) = &r {
            eprintln!("[hamlet-d3d12x] native shader pair {:016x}/{:016x} failed to compile: {e}", prog.vs_hash, prog.ps_hash);
        }
        self.map.lock().unwrap().insert(key, CompiledProgram::cache_slot(&r, disk_backed));
        r
    }

    /// Drop cached entries belonging to any codegen variant other than `keep_variant`.
    pub fn purge_other_variants(&self, keep_variant: u64) -> usize {
        let mut map = self.map.lock().unwrap();
        let before = map.len();
        map.retain(|k, _| k.4 == keep_variant);
        before - map.len()
    }
}

// ---------------------------------------------------------------------------------------------
// Fixed-function state decoding
// ---------------------------------------------------------------------------------------------

/// RT0 of a `D3D12_BLEND_DESC` (328 bytes: `AlphaToCoverage, IndependentBlend, RT[8] x 40`).
pub fn blend_from_desc(b: &[u8]) -> Option<BlendState> {
    let rt = b.get(8..48)?;
    let u = |o: usize| u32::from_le_bytes(rt[o..o + 4].try_into().unwrap());
    let small = |v: u32| v.min(255) as u8;
    Some(BlendState {
        enable: u(0) != 0,
        src: small(u(8)),
        dst: small(u(12)),
        op: small(u(16)),
        src_alpha: small(u(20)),
        dst_alpha: small(u(24)),
        op_alpha: small(u(28)),
        write_mask: rt[36] & 0xF,
    })
}

/// Apply a whole `D3D12_BLEND_DESC` (`IndependentBlendEnable` @4: RT[i] @ `8 + 40 i`, else RT0
/// for every target).
pub fn apply_blend_desc(state: &mut GraphicsState, b: &[u8]) {
    let Some(rt0) = blend_from_desc(b) else { return };
    state.blend = rt0;
    let independent = b.get(4..8).is_some_and(|w| u32::from_le_bytes(w.try_into().unwrap()) != 0);
    state.independent_blend = independent;
    for i in 1..8 {
        state.mrt_blend[i - 1] = if independent { b.get(40 * i..).and_then(blend_from_desc).unwrap_or(rt0) } else { rt0 };
    }
}

/// `PA_SU_SC_MODE_CNTL` bits 11 / 12: polygon offset on front / back faces. Every sampled
/// packet of the title sets both (52 of 52, m6 p3l), so the enable alone says nothing: the
/// offset is whatever `RSSetDepthBiasX` last set, and zero until it is called.
pub fn poly_offset_enabled(pa_su_sc_mode_cntl: u32) -> bool {
    pa_su_sc_mode_cntl & (3 << 11) != 0
}

/// Largest `|DepthBias|` / `|SlopeScaledDepthBias|` taken from a desc. Real values are a few
/// thousand units at most; anything beyond is treated as a desc that is not a
/// `D3D12_RASTERIZER_DESC` and ignored.
const MAX_DESC_DEPTH_BIAS: f32 = 16_777_216.0;
const MAX_DESC_SLOPE_BIAS: f32 = 4096.0;

/// `[DepthBias, DepthBiasClamp, SlopeScaledDepthBias]` of a `D3D12_RASTERIZER_DESC` (`INT` @12,
/// `FLOAT` @16, `FLOAT` @20), as Vulkan's `depthBiasConstantFactor`, `depthBiasClamp` and
/// `depthBiasSlopeFactor`: D3D12 and Vulkan both scale the constant by the minimum resolvable
/// depth difference of the attachment (`2^-n` for an n-bit UNORM format, the exponent of the
/// primitive's largest depth minus 23 for `D32_FLOAT`), so the numbers pass through unchanged.
/// `None` for a short desc or implausible values (a non-finite field counts as 0).
pub fn rasterizer_depth_bias(r: &[u8]) -> Option<[f32; 3]> {
    let w = |o: usize| r.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
    let (bias, clamp, slope) = (w(12)? as i32 as f32, fin(f32::from_bits(w(16)?)), fin(f32::from_bits(w(20)?)));
    (bias.abs() <= MAX_DESC_DEPTH_BIAS && slope.abs() <= MAX_DESC_SLOPE_BIAS).then_some([bias, clamp, slope])
}

/// Apply a `D3D12_RASTERIZER_DESC` (fill mode @0, cull mode @4, front-counter-clockwise @8,
/// depth bias @12..24, `DepthClipEnable` @24). A non-zero bias turns the pipeline's dynamic depth
/// bias on; its values travel with the PSO ([`NativeProgram::desc_bias`], m6 p3m12).
pub fn apply_rasterizer(state: &mut GraphicsState, r: &[u8]) {
    if r.len() >= 12 {
        let u = |o: usize| u32::from_le_bytes(r[o..o + 4].try_into().unwrap());
        state.polygon_mode = match u(0) {
            2 => 1, // D3D12_FILL_MODE_WIREFRAME -> LINE
            _ => 0, // D3D12_FILL_MODE_SOLID (3) or unset -> FILL
        };
        state.cull_mode = u(4).clamp(1, 3) as u8;
        state.front_counter_clockwise = u(8) != 0;
        if r.len() >= 28 {
            state.depth_clip = u(24) != 0;
        }
        if let Some(b) = rasterizer_depth_bias(r) {
            state.depth_bias = crate::cmd::depth_bias_is_set(b[0], b[2]);
        }
    }
}

/// Apply a `D3D12_DEPTH_STENCIL_DESC` / `_DESC1` (enable @0, write mask @4, func @8,
/// stencil enable @12, read / write masks @16 / @17, front face @20, back face @36, and for a
/// `_DESC1` (56 bytes or more) `DepthBoundsTestEnable` @52; a `BOOL` other than 0 / 1 there is
/// not taken as an enable).
pub fn apply_depth_stencil(state: &mut GraphicsState, d: &[u8]) {
    if d.len() >= 12 {
        let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        state.depth_enable = u(0) != 0;
        state.depth_write = u(4) != 0;
        state.depth_func = u(8).clamp(1, 8) as u8;
        if d.len() >= 52 {
            let face = |o: usize| StencilFace {
                fail: u(o).clamp(1, 8) as u8,
                depth_fail: u(o + 4).clamp(1, 8) as u8,
                pass: u(o + 8).clamp(1, 8) as u8,
                func: u(o + 12).clamp(1, 8) as u8,
            };
            state.stencil_enable = u(12) != 0;
            state.stencil_read_mask = d[16];
            state.stencil_write_mask = d[17];
            state.stencil_front = face(20);
            state.stencil_back = face(36);
        }
        if d.len() >= 56 {
            state.depth_bounds = u(52) == 1;
        }
    }
}

/// RT0 blend of a deserialized pipeline packet, reading the dword at +0x0D0 under the public
/// `CB_BLEND0_CONTROL` bit layout. **Inferred** (section 3.3): the packet layout is not
/// documented; only the intro packets were checked against it.
pub fn blend_from_packet(packet: &[u8]) -> Option<BlendState> {
    blend_from_packet_at(packet, 0xD0)
}

/// [`blend_from_packet`] with `CB_BLEND0_CONTROL` at byte `off` (NGG packets: `+0x124`).
pub fn blend_from_packet_at(packet: &[u8], off: usize) -> Option<BlendState> {
    let w = u32::from_le_bytes(packet.get(off..off + 4)?.try_into().ok()?);
    // AMD BLEND_* -> D3D12_BLEND (public GFX10 enum: 0..=10 ZERO..SRC_ALPHA_SATURATE,
    // 13..=14 CONSTANT_COLOR/INV, 15..=18 SRC1_COLOR..INV_SRC1_ALPHA, 19..=20 CONSTANT_ALPHA/INV).
    let f = |x: u32| match x {
        0..=10 => x as u8 + 1,
        13 => 14,
        14 => 15,
        15..=18 => x as u8 + 1,
        19 => 20,
        20 => 21,
        _ => 2,
    };
    // COMB_FCN: 0 ADD, 1 SUBTRACT, 2 MIN, 3 MAX, 4 REVERSE_SUBTRACT -> D3D12_BLEND_OP.
    let op = |x: u32| match x {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 3,
        _ => 1,
    };
    let (cs, cf, cd) = (w & 0x1F, (w >> 5) & 7, (w >> 8) & 0x1F);
    let separate = w & (1 << 29) != 0;
    let (as_, af, ad) = if separate { ((w >> 16) & 0x1F, (w >> 21) & 7, (w >> 24) & 0x1F) } else { (cs, cf, cd) };
    Some(BlendState {
        enable: w & (1 << 30) != 0,
        src: f(cs),
        dst: f(cd),
        op: op(cf),
        src_alpha: f(as_),
        dst_alpha: f(ad),
        op_alpha: op(af),
        write_mask: 0xF,
    })
}

/// Byte offsets of the fixed-function registers in a pipeline packet.
#[derive(Clone, Copy)]
struct PacketMap {
    /// `DB_SHADER_CONTROL` (`+0x68` VS/PS, `+0xBC` NGG): bit 12 = `DEPTH_BEFORE_SHADER`.
    db_shader_ctrl: usize,
    /// `SPI_SHADER_COL_FORMAT` (`+0x70` VS/PS, `+0xC4` NGG): 4-bit export format per MRT (`0` = ZERO).
    spi_shader_col_format: usize,
    /// `CB_TARGET_MASK` (4 bits per MRT).
    cb_target_mask: usize,
    /// `PA_CL_CLIP_CNTL`; `PA_SU_SC_MODE_CNTL` follows at +4.
    pa_cl_clip: usize,
    /// `DB_DEPTH_CONTROL`; `DB_STENCIL_CONTROL` +4, `DB_STENCILREFMASK` +8, `_BF` +12.
    db_depth: usize,
    /// `CB_SHADER_MASK` (4 bits per MRT; shader export channel mask, `+0xCC` VS/PS, `+0x120` NGG).
    cb_shader_mask: usize,
    /// `CB_BLEND0_CONTROL` .. `CB_BLEND7_CONTROL`.
    cb_blend0: usize,
}

/// VS/PS packets (prep H §1.2, confirmed on the post-loading 388-byte packets, p3a1 §4.2).
const VS_PS_MAP: PacketMap =
    PacketMap { db_shader_ctrl: 0x68, spi_shader_col_format: 0x70, cb_target_mask: 0x78, pa_cl_clip: 0x9C, db_depth: 0xB8, cb_shader_mask: 0xCC, cb_blend0: 0xD0 };
/// NGG packets: the whole VS/PS register block shifted by +0x54.
///
/// m6 p3f: p3a1 §4.1 listed `PA_CL_CLIP_CNTL` / `DB_DEPTH_CONTROL` at +0xE8 / +0x104 (a +0x4C
/// shift), two dwords too low. Every NGG packet logged in p3c / p3e / p3f (116 of them, 464 to
/// 520 bytes) has zeros there, and `00080000`, `00201a4x` at +0xF0 / +0xF4 and `007007e7` /
/// `005005e7`, `00030030`, stencil masks at +0x10C.. So NGG draws ran with depth test and depth
/// write off and no culling, which alone kept every depth target at its clear value.
const NGG_MAP: PacketMap =
    PacketMap { db_shader_ctrl: 0xBC, spi_shader_col_format: 0xC4, cb_target_mask: 0xCC, pa_cl_clip: 0xF0, db_depth: 0x10C, cb_shader_mask: 0x120, cb_blend0: 0x124 };

/// Parse `CB_SHADER_MASK` from a deserialized graphics packet (`mesh = true` for NGG).
/// Returns `None` on short packets or when the register is zero (depth-only packets already
/// disable color via `CB_COLOR_CONTROL` / `CB_TARGET_MASK`; synthetic test packets leave `+0xCC` zero).
pub fn packet_cb_shader_mask(packet: &[u8], mesh: bool) -> Option<u32> {
    let m = if mesh { NGG_MAP } else { VS_PS_MAP };
    packet.get(m.cb_shader_mask..m.cb_shader_mask + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).filter(|&sm| sm != 0)
}

/// Read `[SPI_SHADER_COL_FORMAT, CB_TARGET_MASK, CB_COLOR_CONTROL, CB_SHADER_MASK]` from a real
/// deserialized hardware graphics packet (`HAMLET_BBOX_DIAG=1` diagnostic helper).
pub fn packet_bbox_regs(packet: &[u8], mesh: bool) -> Option<[u32; 4]> {
    let u = |o: usize| packet.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    if packet.len() < 380 || u(0).unwrap_or(0) == 0 {
        return None;
    }
    let m = if mesh { NGG_MAP } else { VS_PS_MAP };
    Some([
        u(m.spi_shader_col_format).unwrap_or(0),
        u(m.cb_target_mask).unwrap_or(0),
        u(m.cb_target_mask + 4).unwrap_or(0),
        u(m.cb_shader_mask).unwrap_or(0),
    ])
}

/// AMD `DB_STENCIL_CONTROL` op -> `D3D12_STENCIL_OP` (KEEP for values D3D12 cannot produce).
fn d3d12_stencil_op(amd: u32) -> u8 {
    match amd & 0xF {
        1 => 2, // ZERO
        3 => 3, // REPLACE_TEST
        5 => 4, // ADD_CLAMP = INCR_SAT
        6 => 5, // SUB_CLAMP = DECR_SAT
        7 => 6, // INVERT
        8 => 7, // ADD_WRAP = INCR
        9 => 8, // SUB_WRAP = DECR
        _ => 1, // KEEP (and ONES / REPLACE_OP / logic ops)
    }
}

/// Packet state decoding is on (`HAMLET_PACKET_STATE=0`: the pre-3B fixed state for A/B).
fn packet_state_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("HAMLET_PACKET_STATE").is_ok_and(|v| v == "0"))
}

/// Fixed-function state from the packet registers at `m` (public GFX10 bit layouts):
/// `PA_SU_SC_MODE_CNTL` bit 0 cull front, bit 1 cull back, bit 2 FACE (0 = CCW front);
/// `PA_CL_CLIP_CNTL` bits 26 / 27 `ZCLIP_NEAR/FAR_DISABLE`; `DB_DEPTH_CONTROL` bit 0 stencil,
/// bit 1 Z, bit 2 Z write, bit 3 depth bounds, `[6:4]` ZFUNC, bit 7 back-face stencil, `[10:8]` / `[22:20]` stencil
/// func (AMD 0 NEVER .. 7 ALWAYS = D3D12 1 .. 8); `DB_STENCIL_CONTROL` fail / zpass / zfail
/// nibbles (front `[11:0]`, back `[23:12]`); `DB_STENCILREFMASK` `[15:8]` read mask,
/// `[23:16]` write mask; `CB_BLEND0..7_CONTROL` per MRT, write masks from `CB_TARGET_MASK`.
fn packet_state(packet: &[u8], m: PacketMap, cull_switch: &str) -> GraphicsState {
    let u = |o: usize| packet.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut s = GraphicsState {
        blend: blend_from_packet_at(packet, m.cb_blend0).unwrap_or(BlendState::OPAQUE),
        cull_mode: 1,
        front_counter_clockwise: true,
        ..GraphicsState::default()
    };
    // Real GFX10 serialized packets are >= 380 B and start with a non-zero PM4 header dword at +0.
    // Synthetic zero-padded unit-test packets leave +0 zero and may omit untouched registers.
    let is_real_packet = packet.len() >= 380 && u(0).unwrap_or(0) != 0;
    // Per-MRT blend and write mask (`SPI_SHADER_COL_FORMAT`, `CB_TARGET_MASK`, `CB_COLOR_CONTROL`,
    // `CB_SHADER_MASK`).
    // - `CB_COLOR_CONTROL.MODE` ([6:4]) == 0 (`CB_DISABLE`) or `ROP3` ([23:16]) == 0xAA (`NOOP`)
    //   disables all colour writes even when `CB_TARGET_MASK` is non-zero.
    // - On real packets, `SPI_SHADER_COL_FORMAT == 0` (`SPI_SHADER_ZERO` for all 8 MRTs) also
    //   exports no colour targets from SX (e.g. UAV-only / depth-only / occlusion-query packets
    //   that leave `CB_TARGET_MASK = 0xF` and `CB_COLOR_CONTROL = 0x00CC0010`).
    let cb_ctrl = u(m.cb_target_mask + 4).unwrap_or(0);
    let cb_ctrl_active = is_real_packet || cb_ctrl != 0;
    let target_mask = if cb_ctrl_active {
        let mode = (cb_ctrl >> 4) & 7;
        let rop3 = (cb_ctrl >> 16) & 0xFF;
        if mode == 0 || rop3 == 0xAA {
            if cb_ctrl == 0 || rop3 == 0xAA {
                crate::hwstate::note(|| format!("packet-cb-ctrl-disable cb_ctrl={cb_ctrl:#x}"));
            }
            Some(0)
        } else {
            u(m.cb_target_mask)
        }
    } else {
        u(m.cb_target_mask).filter(|&t| t != 0)
    };
    // Z5 (m6 p3m14a): `CB_SHADER_MASK` (`+0xCC` VS/PS, `+0x120` NGG) masks off channels the
    // pixel shader does not export; effective per-MRT write mask is `CB_TARGET_MASK & CB_SHADER_MASK`.
    // On real packets, `0` is an active zero mask; synthetic zero-padded packets keep ignoring `0`.
    let shader_mask = if is_real_packet {
        u(m.cb_shader_mask)
    } else {
        u(m.cb_shader_mask).filter(|&sm| sm != 0)
    };
    let mut effective_mask = match (target_mask, shader_mask) {
        (Some(t), Some(sm)) => {
            let eff = t & sm;
            if eff != t {
                crate::hwstate::note(|| format!("cb-shader-mask narrowed {t:#x} & {sm:#x} -> {eff:#x}"));
            }
            Some(eff)
        }
        (Some(t), None) => Some(t),
        (None, Some(sm)) => Some(sm),
        (None, None) => None,
    };
    let col_fmt = u(m.spi_shader_col_format).unwrap_or(0);
    if is_real_packet && col_fmt == 0 && effective_mask.unwrap_or(0) != 0 {
        crate::hwstate::note(|| format!("packet-colfmt-zero zeroed eff={:#x} cb_ctrl={cb_ctrl:#x}", effective_mask.unwrap_or(0)));
        effective_mask = Some(0);
    }
    let db_raw = u(m.db_depth);
    // `DB_DEPTH_CONTROL` bit 31 (`DISABLE_COLOR_WRITES_ON_DEPTH_PASS`, without bit 30
    // `ENABLE_COLOR_WRITES_ON_DEPTH_FAIL`) suppresses all colour writes (m6 p3m16).
    if let Some(db) = db_raw
        && db & (1 << 31) != 0
        && db & (1 << 30) == 0
    {
        crate::hwstate::note(|| format!("packet-db-disable-color db={db:#x}"));
        effective_mask = Some(0);
    }
    let mut mrt = [s.blend; 8];
    for (i, b) in mrt.iter_mut().enumerate() {
        if let Some(x) = blend_from_packet_at(packet, m.cb_blend0 + 4 * i) {
            *b = x;
        }
        if let Some(t) = effective_mask {
            b.write_mask = ((t >> (4 * i)) & 0xF) as u8;
        }
    }
    s.blend = mrt[0];
    s.mrt_blend.copy_from_slice(&mrt[1..]);
    s.independent_blend = true;
    if let Some(su) = u(m.pa_cl_clip + 4) {
        let cull_off = std::env::var(cull_switch).is_ok_and(|v| v == "0");
        s.cull_mode = match (su & 3, cull_off) {
            (_, true) | (0, _) => 1,
            (1, _) => 2,
            (2, _) => 3,
            _ => {
                crate::hwstate::note(|| format!("packet-cull-both su={su:#x}"));
                4
            }
        };
        if ((su >> 3) & 3) != 0 {
            let ptype = (su >> 5) & 7;
            s.polygon_mode = match ptype {
                0 => 2, // POINT
                1 => 1, // LINE
                _ => 0, // FILL
            };
            if s.polygon_mode != 0 {
                crate::hwstate::note(|| format!("packet-poly-mode su={su:#x} mode={}", s.polygon_mode));
            }
        }
        s.front_counter_clockwise = su & 4 == 0;
        s.depth_bias = poly_offset_enabled(su) && hamlet_vk::pipeline::depth_bias_used();
    }
    if let Some(clip) = u(m.pa_cl_clip) {
        s.depth_clip = clip & (3 << 26) == 0;
        if clip & (1 << 22) != 0 {
            s.rasterizer_discard = true;
            crate::hwstate::note(|| format!("packet-dx-rast-kill clip={clip:#x}"));
        }
    }
    if let Some(db_sh) = u(m.db_shader_ctrl) {
        // `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` (bit 12, GFX10 0x2880C): HLSL `[earlydepthstencil]`.
        // Live telemetry (m6 p3m19) measured 600 non-kill PSOs (`0x1010`/`0x1410`) vs 3,058 PSOs
        // setting both bit 12 and `KILL_ENABLE` (bit 6, `0x1050`/`0x1450`), where injecting Vulkan
        // `EarlyFragmentTests` visibly clipped alpha-tested geometry and broke exterior lighting.
        if (db_sh >> 12) & 1 != 0 && (db_sh & 0x40) == 0 {
            s.depth_before_shader = true;
            if is_real_packet {
                crate::hwstate::note(|| format!("packet-depth-before-shader db_sh={db_sh:#x}"));
            }
        }
        if is_real_packet && (db_sh & !0x1871) != 0 {
            crate::hwstate::note(|| format!("packet-db-shader-ctrl db_sh={db_sh:#x}"));
        }
    }
    if let Some(db) = db_raw {
        s.depth_enable = db & 2 != 0;
        s.depth_write = db & 4 != 0;
        // `DEPTH_BOUNDS_ENABLE` (bit 3, m6 p3m12).
        s.depth_bounds = db & 8 != 0;
        s.depth_func = ((db >> 4) & 7) as u8 + 1;
        s.stencil_enable = db & 1 != 0;
        let sc = u(m.db_depth + 4).unwrap_or(0);
        let face = |ops: u32, func: u32| StencilFace {
            fail: d3d12_stencil_op(ops),
            pass: d3d12_stencil_op(ops >> 4),
            depth_fail: d3d12_stencil_op(ops >> 8),
            func: (func & 7) as u8 + 1,
        };
        s.stencil_front = face(sc, db >> 8);
        // Without BACKFACE_ENABLE the front state applies to both faces.
        s.stencil_back = if db & 0x80 != 0 { face(sc >> 12, db >> 20) } else { s.stencil_front };
        if let Some(rm) = u(m.db_depth + 8) {
            s.stencil_read_mask = (rm >> 8) as u8;
            s.stencil_write_mask = (rm >> 16) as u8;
        }
    }
    // Clean-room diagnostic census for opaque cull-NONE GE-depth non-writing-depth packets
    // (occlusion / bounding-box state signature) so we observe exact GFX10 register values.
    if is_real_packet && s.cull_mode == 1 && !s.blend.enable && s.depth_enable && !s.depth_write && s.depth_func == 7 && !s.stencil_enable {
        let tm = u(m.cb_target_mask).unwrap_or(0);
        let sm = u(m.cb_shader_mask).unwrap_or(0);
        let cl = u(m.pa_cl_clip).unwrap_or(0);
        let su = u(m.pa_cl_clip + 4).unwrap_or(0);
        let db = db_raw.unwrap_or(0);
        let b0 = u(m.cb_blend0).unwrap_or(0);
        crate::hwstate::note(|| {
            format!(
                "packet-bbox-sig colfmt={col_fmt:#x} tmask={tm:#x} cbctrl={cb_ctrl:#x} smask={sm:#x} clip={cl:#x} su={su:#x} db={db:#x} b0={b0:#x} wm0={:#x}",
                s.blend.write_mask
            )
        });
    }
    s
}

/// Fixed-function state of an NGG pipeline packet (`m6_p3a1_results.md` 4.1, [`NGG_MAP`]).
/// `HAMLET_NGG_CULL=0` turns culling off (A/B).
pub fn ngg_state(packet: &[u8]) -> GraphicsState {
    packet_state(packet, NGG_MAP, "HAMLET_NGG_CULL")
}

/// State of a deserialized VS/PS pipeline from its packet ([`VS_PS_MAP`]): depth, stencil,
/// cull / face, depth clip and per-MRT blend (m6 p3b, prep H §1.2 / p3a1 §4.2). Switches:
/// `HAMLET_PACKET_STATE=0` = blend from the packet only, no culling, no depth (the pre-3B state);
/// `HAMLET_VS_CULL=0` = no culling.
pub fn deserialized_state(packet: &[u8]) -> GraphicsState {
    if !packet_state_enabled() {
        return GraphicsState {
            blend: blend_from_packet(packet).unwrap_or(BlendState::OPAQUE),
            mrt_blend: [blend_from_packet(packet).unwrap_or(BlendState::OPAQUE); 7],
            cull_mode: 1,
            front_counter_clockwise: false,
            ..GraphicsState::default()
        };
    }
    packet_state(packet, VS_PS_MAP, "HAMLET_VS_CULL")
}

#[cfg(test)]
mod p1_bytecode_tests {
    use super::*;

    #[test]
    fn release_bytecode_preserves_metadata_and_disk_key_for_derived_pso() {
        // VS with `s_getpc_b64 s[0:1]` (0xBE80_1F00) + `s_endpgm` (0xBF81_0000); PS with `s_endpgm`.
        let mut vs = Vec::new();
        vs.extend_from_slice(&0xBE80_1F00u32.to_le_bytes());
        vs.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
        let ps = 0xBF81_0000u32.to_le_bytes().to_vec();

        let base = NativeProgram::new(vs, ps, GraphicsState::default())
            .with_ps_input_ena(0x22)
            .with_ps_wave32(Some(true));
        assert!(base.vs_uses_getpc);
        assert!(!base.ps_uses_getpc);
        assert!(base.has_ps);
        assert_eq!(base.vs_len(), 8);
        assert_eq!(base.ps_len(), 4);
        assert!(base.with_bytecode(|v, p| (v.len(), p.len())) == Some((8, 4)));

        let dk_before = graphics_disk_key(&base, Some(0x1000_0000), Some(0x2000_0000)).unwrap();

        // Simulate base PSO releasing bytecode after disk-backed compile, then a derived PSO cloning it.
        base.release_bytecode();
        assert!(base.with_bytecode(|_, _| ()).is_none());

        let derived = base.clone();
        assert!(derived.vs_uses_getpc);
        assert!(!derived.ps_uses_getpc);
        assert!(derived.has_ps);
        assert_eq!(derived.vs_hash, base.vs_hash);
        assert_eq!(derived.ps_hash, base.ps_hash);
        assert_eq!(derived.vs_len(), 8);
        assert_eq!(derived.ps_len(), 4);
        assert_eq!(graphics_disk_key(&derived, Some(0x1000_0000), Some(0x2000_0000)), Some(dk_before));
    }

    #[test]
    fn content_hasher_matches_oneshot_and_zeros() {
        // Test edge lengths and arbitrary chunk boundaries against direct 1-shot hashing.
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_byte = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        for &len in &[0usize, 1, 7, 31, 32, 33, 63, 64, 65, 1024, 65536, 65537] {
            let buf: Vec<u8> = (0..len).map(|_| next_byte()).collect();
            let direct = content_hash(&buf);

            // Feed in uneven chunks: 1, 5, 13, 37, 101, 4099...
            let mut h = ContentHasher::new(len);
            let mut off = 0usize;
            let mut step = 1usize;
            while off < len {
                let take = step.min(len - off);
                h.update(&buf[off..off + take]);
                off += take;
                step = (step * 3 + 2) % 5003 + 1;
            }
            assert_eq!(h.finish(), direct, "chunked mismatch for len={len}");

            // Mixed prefix + zero run + suffix via update_zeros.
            if len >= 17 {
                let mut zbuf = buf.clone();
                let zstart = 7;
                let zend = (len - 5).max(zstart);
                for b in &mut zbuf[zstart..zend] {
                    *b = 0;
                }
                let mut zh = ContentHasher::new(len);
                zh.update(&zbuf[..zstart]);
                zh.update_zeros(zend - zstart);
                zh.update(&zbuf[zend..]);
                assert_eq!(zh.finish(), content_hash(&zbuf), "update_zeros mismatch for len={len}");
            }
        }
    }

    #[test]
    fn unmapped_batch_dedups_filters_non_paged_and_cleans_on_dirty_or_remove() {
        let mem = GpuMemory::default();
        let make_tex = |key: u64, ptr: u64, pages: bool| SampledTexture {
            key,
            index: 0,
            resource: None,
            ptr,
            pages,
            width: 64,
            height: 64,
            mips: 1,
            layers: 1,
            dxgi_format: 28,
            one_d: false,
            last_touch: 1,
            row_pitch: 256,
            bytes: 0x2_0000,
            plan: Arc::new(crate::texsrc::UploadPlan::Linear(Vec::new())),
            shape_sig: key,
            label: Arc::from("test"),
            uploaded_hash: Some(0xABCD),
            uploads: 1,
            failed: false,
            skip: 0,
            unchanged: 0,
            unreadable_streak: 0,
            gpu_owned: false,
            dirty: false,
            dynamic: false,
            unloaded: false,
            had_frontend_image: true,
        };
        mem.track_sampled(make_tex(1, 0x1_0000_0000, true));
        mem.track_sampled(make_tex(2, 0x1_0010_0000, false)); // non-paged: ignored by unmapped batch
        mem.track_sampled(make_tex(3, 0x1_0020_0000, true));

        // Duplicate overlapping ranges only enqueue key 1 once, skip non-paged key 2, enqueue key 3.
        let n = mem.mark_sampled_unmapped_batch(&[
            (0x1_0000_0000, 0x1_0000),
            (0x1_0001_0000, 0x1_0000),
            (0x1_0010_0000, 0x2_0000),
            (0x1_0020_0000, 0x1_0000),
        ]);
        assert_eq!(n, 2);
        mem.with_sampled(|s| {
            assert_eq!(s.unmapped_dirty, vec![1, 3]);
            assert!(s.unmapped_dirty_set.contains(&1) && s.unmapped_dirty_set.contains(&3));
            assert!(!s.unmapped_dirty_set.contains(&2));
            assert!(s.dirty.is_empty(), "pure unmaps must not enter s.dirty");
        });

        // Re-marking key 1 dirty removes it from unmapped_dirty_set.
        assert_eq!(mem.mark_sampled_dirty_batch(&[(0x1_0000_0000, 0x1_0000)], "PageMappings"), 1);
        mem.with_sampled(|s| {
            assert!(!s.unmapped_dirty_set.contains(&1));
            assert!(s.unmapped_dirty_set.contains(&3));
            assert_eq!(s.dirty, vec![1]);
        });

        // Removing key 3 cleans both unmapped_dirty and unmapped_dirty_set.
        mem.with_sampled(|s| {
            s.remove_key(3);
            assert!(!s.unmapped_dirty_set.contains(&3));
            assert!(!s.unmapped_dirty.contains(&3));
        });
    }

    #[test]
    fn note_buffer_mirror_range_skips_untracked_private_pages_and_uav_excludes_range() {
        let mem = GpuMemory::default();
        mem.set_vram_mirror_active(true);
        // Drain initial `vb_slab` promotion entries.
        let _ = mem.take_pending_mirror_pages();

        // 1. Untracked private allocation (plain Vec, neither `is_write_watched` nor `is_pool_host_va`)
        //    MUST NOT be queued for VRAM mirror promotion.
        let untracked = vec![0u8; 2 * 65_536];
        let untracked_va = (untracked.as_ptr() as u64).next_multiple_of(65_536);
        assert!(!crate::sys::is_write_watched(untracked_va as usize));
        assert!(!crate::mirror_sync::is_pool_host_va(untracked_va));
        mem.note_buffer_mirror_range(untracked_va, 65_536, true);
        assert!(
            mem.take_pending_mirror_pages().is_empty(),
            "untracked private page must never be queued for ReBAR promotion"
        );

        // 2. Tier 1 `MEM_WRITE_WATCH` private allocation (`HostAlloc::new_pooled`) IS queued.
        let ww = HostAlloc::new_pooled(65_536).expect("write-watched host alloc");
        let ww_va = ww.ptr() as u64;
        assert!(crate::sys::is_write_watched(ww_va as usize));
        mem.note_buffer_mirror_range(ww_va, 65_536, true);
        assert_eq!(
            mem.take_pending_mirror_pages(),
            vec![(ww_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT, true)]
        );

        // 3. Registered physical pool page (`is_pool_host_va == true`) IS queued even when not
        //    write-watched.
        let pool_id = 0xDEAD_BEEF_9900_0001u64;
        let _tracker = crate::mirror_sync::register_pool(pool_id, untracked_va as usize, 1);
        assert!(crate::mirror_sync::is_pool_host_va(untracked_va));
        mem.note_buffer_mirror_range(untracked_va, 65_536, false);
        assert_eq!(
            mem.take_pending_mirror_pages(),
            vec![(untracked_va >> hamlet_vk::page_table::GUEST_PAGE_SHIFT, false)]
        );
        crate::mirror_sync::unregister_pool(pool_id);

        // 4. Buffer UAV view (`is_uav == true`) MUST queue GPU-writable exclusion instead of
        //    mirror promotion, and subsequent `note_buffer_mirror_range` on that page is skipped.
        let uav_alloc = HostAlloc::new_pooled(65_536).expect("uav host alloc");
        let uav_va = uav_alloc.ptr() as u64;
        mem.register_range(uav_va, 65_536);
        let (guest, recs) = mem.buffer_view_base_sized_ex(uav_va, 4096, 1024, true);
        assert_ne!(guest, 0);
        assert_eq!(recs, 1024);
        assert!(
            mem.take_pending_mirror_pages().is_empty(),
            "UAV buffer view must NOT queue mirror promotion"
        );
        assert_eq!(mem.take_pending_gpu_writable_excludes(), vec![(uav_va, 65_536)]);
        mem.note_buffer_mirror_range(uav_va, 4096, true);
        assert!(
            mem.take_pending_mirror_pages().is_empty(),
            "page already marked GPU-writable must be skipped by note_buffer_mirror_range"
        );
    }

    #[test]
    fn max_adopted_bytes_below_2gib_and_high_window_chunk_crossing_diagnostic() {
        assert!(MAX_ADOPTED_BYTES <= (256 << 20));
        assert!((MAX_ADOPTED_BYTES as u64) < hamlet_vk::page_table::SPARSE_CHUNK_BYTES);

        let mem = GpuMemory::default();
        let high_base = (hamlet_vk::page_table::HIGH_FIRST as u64)
            << hamlet_vk::page_table::GUEST_PAGE_SHIFT;
        let chunk = hamlet_vk::page_table::SPARSE_CHUNK_BYTES;

        // Low-space spans (< 4 GiB) never count as high-window crossings.
        assert!(!mem.check_high_window_chunk_crossing(chunk - 0x1000, 0x1_0000, 0x2000, "low"));
        // High-window span ending right at the 2 GiB boundary (last byte in chunk 2) does not cross.
        assert!(!mem.check_high_window_chunk_crossing(high_base + chunk - 0x1000, 0x2_0000, 0x1000, "exact"));
        // 1-byte high-window access never crosses.
        assert!(!mem.check_high_window_chunk_crossing(high_base + chunk - 1, 0x2_0000, 1, "one_byte"));
        assert_eq!(mem.high_window_2gib_crossings.load(Ordering::Relaxed), 0);

        // High-window span crossing from chunk 2 into chunk 3 increments the counter.
        assert!(mem.check_high_window_chunk_crossing(high_base + chunk - 0x1000, 0x3_0000, 0x2000, "view"));
        assert_eq!(mem.high_window_2gib_crossings.load(Ordering::Relaxed), 1);

        // Placed buffer inside an aliased virtual_only high-window region crossing 2 GiB is caught.
        let virt_host = 0x10_0000_0000u64;
        let virt_len = 2 * chunk;
        let virt_gva = mem
            .alias
            .write()
            .unwrap()
            .alias_virtual(virt_host, virt_len)
            .expect("alias 4 GiB virtual region");
        assert_eq!(virt_gva, high_base);
        // Intra-chunk placed buffer: no crossing.
        assert!(!mem.check_placed_buffer_high_window_crossing(virt_host + chunk - 0x2000, 0x2000));
        assert_eq!(mem.high_window_2gib_crossings.load(Ordering::Relaxed), 1);
        // Crossing placed buffer: caught and counted.
        assert!(mem.check_placed_buffer_high_window_crossing(virt_host + chunk - 0x1000, 0x2000));
        assert_eq!(mem.high_window_2gib_crossings.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn bound_extent_from_caps_adopted_runs_and_sparse_uav_views_track_bounded_writes() {
        let mem = GpuMemory::default();
        mem.set_vram_mirror_active(true);
        mem.set_sparse_va_active(true);
        let _ = mem.take_pending_mirror_pages(); // drain initial vb_slab seed

        // Simulate a 16 MiB `ADOPTED` title heap run (registered in both `ranges`, `adopted_runs`,
        // and `alias` with `adopted = true`).
        let adopted_base = 0x2_0000_0000u64;
        let adopted_len = 16u64 << 20;
        mem.register_range(adopted_base, adopted_len);
        mem.adopted_runs.lock().unwrap().push((adopted_base, adopted_len, adopted_base + 0x1000));
        assert!(mem.alias.write().unwrap().alias_adopted(adopted_base, adopted_len).is_some());

        // Root UAV inside an adopted run with NO explicit D3D12Resource must cap at 64 KiB
        // under `sparse_va_active`, while `sparse_va_active == false` preserves exact M7-V1
        // rollback parity (returning the full adopted-run remaining extent).
        let uav_va = adopted_base + 0x4_0000;
        assert_eq!(
            mem.bound_extent_from(uav_va),
            hamlet_vk::page_table::GUEST_PAGE_SIZE,
            "root UAV inside adopted run must cap at 64 KiB when sparse_va is active"
        );
        // Near end of adopted run (< 64 KiB remaining): clamps to remaining adopted bytes.
        assert_eq!(mem.bound_extent_from(adopted_base + adopted_len - 4096), 4096);

        // Rollback parity (`HAMLET_SPARSE_VA=0`): full adopted-run remaining extent preserved.
        mem.set_sparse_va_active(false);
        assert_eq!(
            mem.bound_extent_from(uav_va),
            adopted_len - 0x4_0000,
            "HAMLET_SPARSE_VA=0 must preserve M7-V1 bound_extent_from behavior on adopted runs"
        );
        mem.set_sparse_va_active(true);

        // Explicit D3D12Resource inside the adopted run STILL returns its exact remaining extent
        // in BOTH sparse_va and rollback modes!
        let res_va = adopted_base + 0x8_0000;
        mem.register_range(res_va, 256 << 10);
        assert_eq!(mem.bound_extent_from(res_va), 256 << 10);
        mem.set_sparse_va_active(false);
        assert_eq!(mem.bound_extent_from(res_va), 256 << 10);
        mem.set_sparse_va_active(true);

        // Descriptor-table UAV view under `sparse_va_active == false` (legacy rollback):
        // preserves M7-V1 `gpu_writable` exclusion so UAV pages stay on coherent `VkHostMemory`.
        mem.set_sparse_va_active(false);
        let _ = mem.buffer_view_base_sized_ex(res_va, 8192, 2048, true);
        assert_eq!(
            mem.take_pending_gpu_writable_excludes(),
            vec![(res_va, hamlet_vk::page_table::GUEST_PAGE_SIZE)],
            "legacy HAMLET_SPARSE_VA=0 UAV descriptor creation must queue gpu_writable exclusion"
        );
        assert!(
            mem.take_pending_gpu_uav_writes().is_empty(),
            "UAV descriptor creation must NOT spuriously mark pages VramGpuDirty"
        );

        let big_va = 0x3_0000_0000u64;
        mem.register_range(big_va, 64 << 20);
        let _ = mem.buffer_view_base_sized_ex(big_va, 64 << 20, 16 << 20, true);
        assert!(
            !mem.take_pending_gpu_writable_excludes().is_empty(),
            "legacy oversized UAV descriptor still queues gpu_writable exclusion"
        );
        assert!(
            mem.take_pending_gpu_uav_writes().is_empty(),
            "oversized descriptor-table UAV must not mark whole heap VramGpuDirty"
        );
        mem.set_sparse_va_active(true);

        // Under `sparse_va_active == true`:
        // 1. Descriptor-table UAV writes are never tracked at execution time, so the view MUST
        //    queue `gpu_writable` exclusion (coherent `HOST_CACHED` Spill Slab) and MUST NOT queue
        //    a ReBAR promotion (an untracked `VramClean` ReBAR page gets overwritten by Host Shadow
        //    syncs / evictions and CPU reads observe stale bytes).
        let uav_sparse_alloc = HostAlloc::new_pooled(65_536).expect("sparse uav alloc");
        let uav_sparse_host = uav_sparse_alloc.ptr() as u64;
        mem.register_range(uav_sparse_host, 65_536);
        let _ = mem.buffer_view_base_sized_ex(uav_sparse_host, 8192, 2048, true);
        assert_eq!(
            mem.take_pending_gpu_writable_excludes(),
            vec![(uav_sparse_host, hamlet_vk::page_table::GUEST_PAGE_SIZE)],
            "sparse VA descriptor-table UAV must queue gpu_writable exclusion"
        );
        assert!(
            mem.take_pending_gpu_uav_writes().is_empty(),
            "sparse VA UAV descriptor creation must NOT spuriously mark pages VramGpuDirty"
        );
        assert!(
            mem.take_pending_mirror_pages().is_empty(),
            "sparse VA descriptor-table UAV must NOT queue a ReBAR promotion"
        );

        // 2. True CPU-readback pages marked via `note_gpu_writable_range` (`HEAP_TYPE_READBACK`,
        //    `ResolveQueryData`, `CopyImageToBuffer`): an explicit buffer promotion request on a
        //    page already in `gpu_writable_seen_cache` must NOT be short-circuited (so
        //    `ensure_native_backing_for_page` guarantees the page is bound into a Spill Slab),
        //    while passive `explicit=false` skips.
        let rb_alloc = HostAlloc::new_pooled(65_536).expect("sparse readback host alloc");
        let rb_host = rb_alloc.ptr() as u64;
        mem.register_range(rb_host, 65_536);
        mem.note_gpu_writable_range(rb_host, 4096);
        let _ = mem.take_pending_gpu_writable_excludes();
        mem.note_buffer_mirror_range(rb_host, 4096, false);
        assert!(
            mem.take_pending_mirror_pages().is_empty(),
            "passive mirror note on gpu_writable page still skips"
        );
        mem.note_buffer_mirror_range(rb_host, 4096, true);
        assert_eq!(
            mem.take_pending_mirror_pages(),
            vec![(rb_host >> hamlet_vk::page_table::GUEST_PAGE_SHIFT, true)],
            "explicit buffer promotion in sparse mode must not short-circuit on gpu_writable_seen_cache"
        );
    }

    #[test]
    fn adopted_run_grid_straddle_covers_full_requested_span() {
        let chunk = MAX_ADOPTED_BYTES as u64; // 256 MiB
        let left_base = 0x1d2_5000_0000u64;
        let seam = left_base + chunk; // 0x1d2_6000_0000 (256 MiB boundary)
        let right_end = seam + chunk; // 0x1d2_7000_0000

        // Simulate `bvh_blas_dest` straddling the 256 MiB grid boundary (`va .. va + min_len`).
        let va = seam - 0x1_1500;
        let min_len = 0x4_0000u64; // 256 KiB straddling `seam`
        let need_end = va + min_len;
        assert_ne!(va & !(chunk - 1), (need_end - 1) & !(chunk - 1));

        // 1. Both adjacent 256 MiB adopted chunks already exist: bridges tight 64 KiB-aligned span.
        let (b1, e1) = clip_adopted_run(
            left_base,
            right_end,
            va,
            min_len,
            true,
            &[(left_base, seam), (seam, right_end)],
        )
        .expect("straddling full-span request across two existing 256 MiB chunks must succeed");
        assert!(b1 <= va && e1 >= need_end, "must cover full [va .. va+min_len)");
        assert_eq!(b1 & 0xFFFF, 0);
        assert_eq!(e1 & 0xFFFF, 0);
        assert!(e1 - b1 <= chunk);
        assert!(e1 - b1 < hamlet_vk::page_table::SPARSE_CHUNK_BYTES);

        // 2. Only the right 256 MiB chunk already exists (previously truncated `end = seam < need_end` -> None!).
        let (b2, e2) = clip_adopted_run(left_base, right_end, va, min_len, true, &[(seam, right_end)])
            .expect("straddling request when right 256 MiB chunk exists must not truncate at seam");
        assert!(b2 <= va && e2 >= need_end);
        assert!(e2 - b2 <= chunk);

        // 3. Only the left 256 MiB chunk already exists: emits tight seam bridge instead of overlapping 256 MiB.
        let (b3, e3) = clip_adopted_run(left_base, right_end, va, min_len, true, &[(left_base, seam)])
            .expect("straddling request when left 256 MiB chunk exists must bridge seam cleanly");
        assert!(b3 <= va && e3 >= need_end);
        assert_eq!(e3 - b3, 0x5_0000);

        // 4. Unclipped widened raw run > 256 MiB with no existing chunks: trimmed to <= MAX_ADOPTED_BYTES.
        let (b4, e4) = clip_adopted_run(left_base, seam + 0x10_0000, va, min_len, true, &[])
            .expect("widened straddle with no existing chunks must cover full span");
        assert!(b4 <= va && e4 >= need_end);
        assert!(e4 - b4 <= chunk);

        // 5. Normal non-straddling adoption still clips cleanly against neighboring chunks without overlap.
        let inner_va = seam + 0x20_0000;
        let (b5, e5) = clip_adopted_run(
            left_base,
            right_end,
            inner_va,
            0x1_0000,
            false,
            &[(left_base, seam)],
        )
        .expect("normal adoption next to left chunk");
        assert_eq!(b5, seam);
        assert_eq!(e5, right_end);
    }
}
