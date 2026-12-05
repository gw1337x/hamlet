//! Where a sampled texture's texels live and how they become upload data (milestone 6 phase 2C).
//!
//! * [`SrvView`]: the fields of a `D3D12_SHADER_RESOURCE_VIEW_DESC` the presenter needs.
//! * [`plan_texture`]: which subresources an SRV samples (every mip from `MostDetailedMip`,
//!   every array slice of the view) and where each one sits in the resource's memory: Hamlet's
//!   linear footprint, or GFX10 `SW_64KB_D` / `_S` tiles for `XG_TEXTURE_LAYOUT` `0x10A` /
//!   `0x109` (placed where Hamlet's `GetResourceTiling` put them, detiled with
//!   [`crate::gfx10_tiling`]).
//! * [`TexSourceState`]: a CPU view of `CopyPageMappings*X` (reserved resources have no CPU
//!   backing; their texels are gathered page by page from the pool pages mapped into them) and
//!   the counters of why an SRV still samples the default texture.

use crate::com::*;
use crate::gfx10_tiling::{self as g, Equation, MipPlace};
use crate::services::TileLayout;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// `D3D12_SRV_DIMENSION` values used here.
pub const SRV_DIM_TEXTURE1D: u32 = 2;
pub const SRV_DIM_TEXTURE1DARRAY: u32 = 3;
pub const SRV_DIM_TEXTURE2D: u32 = 4;
pub const SRV_DIM_TEXTURE2DARRAY: u32 = 5;
pub const SRV_DIM_TEXTURE2DMS: u32 = 6;
pub const SRV_DIM_TEXTURE2DMSARRAY: u32 = 7;
pub const SRV_DIM_TEXTURE3D: u32 = 8;
pub const SRV_DIM_TEXTURECUBE: u32 = 9;
pub const SRV_DIM_TEXTURECUBEARRAY: u32 = 10;

/// Bytes of one CPU page mapping (`CopyPageMappings*X` pages are 64 KiB).
pub const MAP_PAGE: u64 = 64 * 1024;

/// SRV desc fields: `Format +0`, `ViewDimension +4`, then the `Texture2D` / `Texture2DArray`
/// union at +16 (`MostDetailedMip`, `MipLevels`, and for arrays `FirstArraySlice`, `ArraySize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SrvView {
    pub format: u32,
    pub dim: u32,
    pub most_detailed: u32,
    /// `u32::MAX` (or 0) = every remaining mip.
    pub mip_levels: u32,
    pub first_slice: u32,
    /// 0 = every remaining slice.
    pub array_size: u32,
    /// `PlaneSlice` (1 = stencil plane of a depth-stencil resource).
    pub plane_slice: u32,
}

impl SrvView {
    /// The view of a null desc on `desc`: the whole resource, its own format.
    pub fn whole(desc: &ResourceDesc) -> Self {
        let dim = match (desc.dimension, desc.depth_or_array_size > 1) {
            (2, true) => SRV_DIM_TEXTURE1DARRAY,
            (2, false) => SRV_DIM_TEXTURE1D,
            (_, true) => SRV_DIM_TEXTURE2DARRAY,
            (_, false) => SRV_DIM_TEXTURE2D,
        };
        Self { format: 0, dim, most_detailed: 0, mip_levels: u32::MAX, first_slice: 0, array_size: 0, plane_slice: 0 }
    }

    /// Parse the first 32..=36 bytes of an SRV desc.
    pub fn parse(b: &[u8]) -> Option<Self> {
        let u = |o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let dim = u(4)?;
        let array = dim == SRV_DIM_TEXTURE2DARRAY;
        // TextureCube {MostDetailedMip, MipLevels, MinLOD}: 6 faces from slice 0;
        // TextureCubeArray {MostDetailedMip, MipLevels, First2DArrayFace, NumCubes, MinLOD}.
        let (first_slice, array_size, plane_slice) = match dim {
            _ if array => (u(24)?, u(28)?, u(32).unwrap_or(0)),
            // Texture1DArray {MostDetailedMip, MipLevels, FirstArraySlice, ArraySize, MinLOD}.
            SRV_DIM_TEXTURE1DARRAY => (u(24)?, u(28)?, 0),
            // Texture2D {MostDetailedMip +16, MipLevels +20, PlaneSlice +24, ResourceMinLODClamp +28}.
            SRV_DIM_TEXTURE2D => (0, 1, u(24).unwrap_or(0)),
            SRV_DIM_TEXTURECUBE => (0, 6, 0),
            SRV_DIM_TEXTURECUBEARRAY => (u(24)?, u(28)?.saturating_mul(6), 0),
            _ => (0, 1, 0),
        };
        Some(Self { format: u(0)?, dim, most_detailed: u(16)?, mip_levels: u(20)?, first_slice, array_size, plane_slice })
    }

    /// The `(format, dimension, most detailed mip)` triple older call sites use.
    pub fn from_triple((format, dim, most_detailed): (u32, u32, u32)) -> Self {
        Self { format, dim, most_detailed, mip_levels: u32::MAX, first_slice: 0, array_size: 1, plane_slice: 0 }
    }

    /// `true` when this SRV reads the stencil plane of a depth-stencil resource
    /// (`X32_TYPELESS_G8X24_UINT = 22`, `X24_TYPELESS_G8_UINT = 47`,
    /// `X16_TYPELESS_G8_UINT = 120`, or `PlaneSlice == 1`).
    pub fn is_stencil_view(&self) -> bool {
        matches!(self.format, 22 | 47 | 120) || self.plane_slice == 1
    }

    /// 16-bit tag that keys a non-default view of a resource separately (0 = default view).
    pub fn variant(&self, desc: &ResourceDesc) -> u64 {
        let whole = Self::whole(desc);
        let all_mips = self.mip_levels == 0 || self.mip_levels == u32::MAX;
        let all_slices = self.array_size == 0 || self.array_size as u64 >= desc.depth_or_array_size as u64;
        let default = self.most_detailed == 0 && all_mips && self.first_slice == 0 && (all_slices || self.dim == SRV_DIM_TEXTURE2D);
        if default && (self.dim == whole.dim || self.dim == SRV_DIM_TEXTURE2D) && (self.format == 0 || self.format == desc.format) {
            return 0;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in [self.format, self.dim, self.most_detailed, self.mip_levels, self.first_slice, self.array_size] {
            h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        ((h >> 48) ^ (h & 0xFFFF)).max(1)
    }
}

/// One subresource of a linear (Hamlet footprint) texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearSub {
    /// Byte offset from the source base.
    pub offset: u64,
    pub row_pitch: u32,
    pub rows: u32,
    pub row_bytes: u32,
}

/// One subresource of a GFX10-tiled texture: its region base, GFX10 in-region placement, and
/// D3D/Vulkan output element extent (`out_w <= place.w`, `out_h <= place.h`; smaller than
/// `place` on non-PoT BC mips where GFX10 `ceil(W_el / 2^m)` adds trailing tile padding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledSub {
    pub offset: u64,
    pub place: MipPlace,
    pub out_w: u32,
    pub out_h: u32,
}

/// How to turn source bytes into tightly packed, mip-major upload data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadPlan {
    Linear(Vec<LinearSub>),
    Tiled { eq: Equation, subs: Vec<TiledSub> },
}

impl UploadPlan {
    /// Bytes from the source base the plan reads.
    pub fn span(&self) -> u64 {
        match self {
            Self::Linear(v) => v.iter().map(|s| s.offset + s.row_pitch as u64 * (s.rows.max(1) as u64 - 1) + s.row_bytes as u64).max().unwrap_or(0),
            Self::Tiled { eq, subs } => subs.iter().map(|s| s.offset + g::region_bytes_of(eq, &s.place)).max().unwrap_or(0),
        }
    }

    pub fn is_tiled(&self) -> bool {
        matches!(self, Self::Tiled { .. })
    }

    /// Row pitch of the first subresource (0 for tiled data).
    pub fn first_row_pitch(&self) -> u32 {
        match self {
            Self::Linear(v) => v.first().map_or(0, |s| s.row_pitch),
            Self::Tiled { .. } => 0,
        }
    }

    /// Total tightly-packed byte count produced by [`Self::pack`].
    pub fn packed_bytes(&self) -> usize {
        match self {
            Self::Linear(v) => v.iter().map(|s| (s.rows as usize).saturating_mul(s.row_bytes as usize)).sum(),
            Self::Tiled { eq, subs } => {
                let bpe = eq.bpe() as usize;
                subs.iter().map(|s| (s.out_w as usize).saturating_mul(s.out_h as usize).saturating_mul(bpe)).sum()
            }
        }
    }

    /// Packed upload data from `raw` (which starts at the source base).
    pub fn pack(&self, raw: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::Linear(v) => {
                let mut out = Vec::with_capacity(self.packed_bytes());
                for s in v {
                    let row_bytes = s.row_bytes as usize;
                    if s.row_pitch == s.row_bytes {
                        let start = s.offset as usize;
                        if let Some(total) = (s.rows as usize).checked_mul(row_bytes)
                            && let Some(end) = start.checked_add(total)
                            && let Some(slice) = raw.get(start..end)
                        {
                            out.extend_from_slice(slice);
                            continue;
                        }
                    }
                    for r in 0..s.rows as u64 {
                        let a = (s.offset + r * s.row_pitch as u64) as usize;
                        let row = raw.get(a..a + row_bytes).ok_or_else(|| format!("linear row past the source at {a:#x}"))?;
                        out.extend_from_slice(row);
                    }
                }
                Ok(out)
            }
            Self::Tiled { eq, subs } => {
                // Validate every subresource source offset up front before allocating the packed buffer.
                for s in subs {
                    if raw.get(s.offset as usize..).is_none() {
                        return Err(format!("tiled region past the source at {:#x}", s.offset));
                    }
                }
                let total = self.packed_bytes();
                let mut out = vec![0u8; total];
                let bpe = eq.bpe() as usize;
                let mut pos = 0usize;
                for s in subs {
                    let src = raw.get(s.offset as usize..).ok_or_else(|| format!("tiled region past the source at {:#x}", s.offset))?;
                    let sub_bytes = (s.out_w as usize)
                        .checked_mul(s.out_h as usize)
                        .and_then(|n| n.checked_mul(bpe))
                        .ok_or_else(|| format!("tiled region at {:#x} overflows packed size", s.offset))?;
                    let dst = out
                        .get_mut(pos..pos + sub_bytes)
                        .ok_or_else(|| format!("tiled region at {:#x} overflows output buffer", s.offset))?;
                    detile_mip_into(src, eq, &s.place, s.out_w, s.out_h, dst).ok_or_else(|| format!("tiled region at {:#x} is short", s.offset))?;
                    pos += sub_bytes;
                }
                Ok(out)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum RowCopyMode {
    Single,
    Run2,
    Run4,
    Run8,
    Run16,
}

#[inline]
fn has_contiguous_run<const BPE: usize, const RUN: usize>(tx: &[u32], ty: &[u32]) -> bool {
    let chunk = BPE * RUN;
    let align_mask = chunk - 1;
    if tx.len() < RUN || tx.len() % RUN != 0 {
        return false;
    }
    if !ty.iter().all(|&v| (v as usize & align_mask) == 0) {
        return false;
    }
    (0..tx.len()).step_by(RUN).all(|x| {
        let base = tx[x];
        if (base as usize & align_mask) != 0 {
            return false;
        }
        (1..RUN).all(|j| tx[x + j] == base + (j * BPE) as u32)
    })
}

#[inline(always)]
fn copy_row_single<const BPE: usize>(blk: &[u8], ty_y: usize, tx: &[u32], dst: &mut [u8], block_bytes: usize) {
    let mask = block_bytes - BPE;
    for (dst_el, &tx_val) in dst.chunks_exact_mut(BPE).zip(tx) {
        let off = ((tx_val as usize) | ty_y) & mask;
        dst_el.copy_from_slice(&blk[off..off + BPE]);
    }
}

#[inline(always)]
fn copy_row_grouped<const BPE: usize, const RUN: usize, const CHUNK: usize>(
    blk: &[u8],
    ty_y: usize,
    tx: &[u32],
    dst: &mut [u8],
    block_bytes: usize,
) {
    let group_mask = block_bytes - CHUNK;
    let elem_mask = block_bytes - BPE;
    let groups = tx.len() / RUN;
    let bulk_bytes = groups * CHUNK;
    let (dst_bulk, dst_tail) = dst.split_at_mut(bulk_bytes);
    for (g, dst_grp) in dst_bulk.chunks_exact_mut(CHUNK).enumerate() {
        let off = ((tx[g * RUN] as usize) | ty_y) & group_mask;
        dst_grp.copy_from_slice(&blk[off..off + CHUNK]);
    }
    for (dst_el, &tx_val) in dst_tail.chunks_exact_mut(BPE).zip(&tx[groups * RUN..]) {
        let off = ((tx_val as usize) | ty_y) & elem_mask;
        dst_el.copy_from_slice(&blk[off..off + BPE]);
    }
}

fn detile_mip_const<const BPE: usize>(src: &[u8], eq: &Equation, p: &MipPlace, out_w: u32, out_h: u32, dst: &mut [u8]) -> Option<()> {
    let block_bytes = eq.block_bytes() as usize;
    if !block_bytes.is_power_of_two() || block_bytes < BPE {
        return None;
    }
    let w = out_w as usize;
    let h = out_h as usize;
    let row_bytes = w * BPE;
    if let Some((tx_org, ty_org)) = p.tail {
        let blk = src.get(..block_bytes)?;
        let tx_end = (tx_org as usize).checked_add(w)?;
        let ty_end = (ty_org as usize).checked_add(h)?;
        let tx_slice = eq.tx.get(tx_org as usize..tx_end)?;
        let ty_slice = eq.ty.get(ty_org as usize..ty_end)?;
        for (dst_row, &ty_val) in dst.chunks_exact_mut(row_bytes).zip(ty_slice) {
            copy_row_single::<BPE>(blk, ty_val as usize, tx_slice, dst_row, block_bytes);
        }
        return Some(());
    }
    let bw = eq.bw() as usize;
    let bh = eq.bh() as usize;
    let tx_full = eq.tx.get(..bw)?;
    let ty_full = eq.ty.get(..bh)?;
    let pitch_blocks = p.pitch_blocks as usize;
    let x_blocks = w.div_ceil(bw);
    let y_blocks = h.div_ceil(bh);
    if x_blocks > pitch_blocks || y_blocks > p.height_blocks as usize {
        return None;
    }
    let mode = match BPE {
        16 if block_bytes >= 32 && has_contiguous_run::<16, 2>(tx_full, ty_full) => RowCopyMode::Run2,
        8 if block_bytes >= 16 && has_contiguous_run::<8, 2>(tx_full, ty_full) => RowCopyMode::Run2,
        4 if block_bytes >= 16 && has_contiguous_run::<4, 4>(tx_full, ty_full) => RowCopyMode::Run4,
        2 if block_bytes >= 16 && has_contiguous_run::<2, 8>(tx_full, ty_full) => RowCopyMode::Run8,
        1 if block_bytes >= 16 && has_contiguous_run::<1, 16>(tx_full, ty_full) => RowCopyMode::Run16,
        1 if block_bytes >= 8 && has_contiguous_run::<1, 8>(tx_full, ty_full) => RowCopyMode::Run8,
        _ => RowCopyMode::Single,
    };
    let block_log2 = eq.block_log2;
    for by in 0..y_blocks {
        let y_base = by * bh;
        let tile_h = (h - y_base).min(bh);
        let blk_row_base = by * pitch_blocks;
        for bx in 0..x_blocks {
            let x_base = bx * bw;
            let tile_w = (w - x_base).min(bw);
            let blk_start = (blk_row_base + bx) << block_log2;
            let blk = src.get(blk_start..blk_start + block_bytes)?;
            let x_base_bytes = x_base * BPE;
            let tile_row_bytes = tile_w * BPE;
            let tx_sub = &tx_full[..tile_w];
            let ty_sub = &ty_full[..tile_h];
            match (BPE, mode) {
                (16, RowCopyMode::Run2) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<16, 2, 32>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                (8, RowCopyMode::Run2) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<8, 2, 16>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                (4, RowCopyMode::Run4) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<4, 4, 16>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                (2, RowCopyMode::Run8) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<2, 8, 16>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                (1, RowCopyMode::Run16) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<1, 16, 16>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                (1, RowCopyMode::Run8) => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_grouped::<1, 8, 8>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
                _ => {
                    for (ly, &ty_val) in ty_sub.iter().enumerate() {
                        let dst_off = (y_base + ly) * row_bytes + x_base_bytes;
                        copy_row_single::<BPE>(blk, ty_val as usize, tx_sub, &mut dst[dst_off..dst_off + tile_row_bytes], block_bytes);
                    }
                }
            }
        }
    }
    Some(())
}

/// Fast tile-localized GFX10 detiler writing tight rows of `0..out_w` × `0..out_h` elements
/// (`out_w <= p.w`, `out_h <= p.h`) into pre-allocated `dst` (`out_w * out_h * eq.bpe()` bytes).
/// Bit-identical to [`g::detile_mip`] cropped to `(out_w, out_h)`.
pub fn detile_mip_into(src: &[u8], eq: &Equation, p: &MipPlace, out_w: u32, out_h: u32, dst: &mut [u8]) -> Option<()> {
    if out_w > p.w || out_h > p.h {
        return None;
    }
    if (src.len() as u64) < g::region_bytes_of(eq, p) {
        return None;
    }
    let bpe = eq.bpe() as usize;
    let want = (out_w as usize).checked_mul(out_h as usize)?.checked_mul(bpe)?;
    if dst.len() != want {
        return None;
    }
    if want == 0 {
        return Some(());
    }
    match bpe {
        1 => detile_mip_const::<1>(src, eq, p, out_w, out_h, dst),
        2 => detile_mip_const::<2>(src, eq, p, out_w, out_h, dst),
        4 => detile_mip_const::<4>(src, eq, p, out_w, out_h, dst),
        8 => detile_mip_const::<8>(src, eq, p, out_w, out_h, dst),
        16 => detile_mip_const::<16>(src, eq, p, out_w, out_h, dst),
        _ => {
            let full = (p.w as usize).checked_mul(p.h as usize)?.checked_mul(bpe)?;
            let mut tmp = Vec::with_capacity(full);
            g::detile_mip(src, eq, p, &mut tmp)?;
            let src_row = p.w as usize * bpe;
            let dst_row = out_w as usize * bpe;
            for y in 0..out_h as usize {
                dst[y * dst_row..(y + 1) * dst_row].copy_from_slice(&tmp[y * src_row..y * src_row + dst_row]);
            }
            Some(())
        }
    }
}

/// A planned sampled texture (offsets relative to the resource's first byte).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTexture {
    pub format: u32,
    /// Pixel extent of the first uploaded mip.
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    pub plan: UploadPlan,
    /// A `TEXTURE1D` resource (m6 p3h): uploaded as a Vulkan 1D image.
    pub one_d: bool,
}

/// `false` with `HAMLET_DETILE=0`: sample `0x10A` / `0x109` textures as linear (A/B check).
pub fn detile_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_DETILE").map_or(true, |v| v != "0"))
}

/// Deterministic 64-bit signature of a texture's shape + view + detile mode, used by
/// `GpuMemory::touch_sampled_fast` to skip re-planning unchanged placed SRVs in O(1).
pub fn shape_sig(desc: &ResourceDesc, view: Option<SrvView>, detile: bool) -> u64 {
    let v = view.unwrap_or_else(|| SrvView::whole(desc));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, x: u64| {
        *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, desc.dimension as u64);
    mix(&mut h, desc.width);
    mix(&mut h, desc.height as u64);
    mix(&mut h, desc.depth_or_array_size as u64);
    mix(&mut h, desc.mip_levels as u64);
    mix(&mut h, desc.format as u64);
    mix(&mut h, desc.sample_desc.count as u64);
    mix(&mut h, desc.layout as u64);
    mix(&mut h, v.format as u64);
    mix(&mut h, v.dim as u64);
    mix(&mut h, v.most_detailed as u64);
    mix(&mut h, v.mip_levels as u64);
    mix(&mut h, v.first_slice as u64);
    mix(&mut h, v.array_size as u64);
    mix(&mut h, v.plane_slice as u64);
    mix(&mut h, detile as u64);
    h.max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PlanKey {
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    layout: u32,
    view: Option<SrvView>,
    detile: bool,
}

/// Cached texture upload plan (shared across SRVs with identical shape/view/detile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedPlan {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    pub plan: Arc<UploadPlan>,
    pub span: u64,
    pub first_row_pitch: u32,
    pub one_d: bool,
}

const MAX_PLAN_CACHE_ENTRIES: usize = 16_384;

fn plan_cache() -> &'static RwLock<HashMap<PlanKey, Result<Arc<CachedPlan>, &'static str>>> {
    static CACHE: OnceLock<RwLock<HashMap<PlanKey, Result<Arc<CachedPlan>, &'static str>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::with_capacity(512)))
}

/// Memoized [`plan_texture`] returning a shared [`Arc<CachedPlan>`] without cloning subresource
/// vectors. The `len` range check runs after the cache lookup so views of the same shape share one
/// cached plan regardless of backing allocation size.
pub fn plan_texture_cached(desc: &ResourceDesc, view: Option<SrvView>, len: u64, detile: bool) -> Result<Arc<CachedPlan>, &'static str> {
    let key = PlanKey {
        dimension: desc.dimension,
        width: desc.width,
        height: desc.height,
        depth_or_array_size: desc.depth_or_array_size,
        mip_levels: desc.mip_levels,
        format: desc.format,
        sample_count: desc.sample_desc.count,
        layout: desc.layout,
        view,
        detile,
    };
    let cached = {
        let map = plan_cache().read().unwrap();
        map.get(&key).cloned()
    };
    let entry = match cached {
        Some(res) => res,
        None => {
            let computed = plan_texture_uncached(desc, view, detile).map(|p| {
                let span = p.plan.span();
                let first_row_pitch = p.plan.first_row_pitch();
                Arc::new(CachedPlan {
                    format: p.format,
                    width: p.width,
                    height: p.height,
                    mips: p.mips,
                    layers: p.layers,
                    plan: Arc::new(p.plan),
                    span,
                    first_row_pitch,
                    one_d: p.one_d,
                })
            });
            let mut map = plan_cache().write().unwrap();
            if map.len() >= MAX_PLAN_CACHE_ENTRIES {
                map.clear();
            }
            map.entry(key).or_insert_with(|| computed.clone()).clone()
        }
    }?;
    if entry.span > len {
        return Err("range");
    }
    Ok(entry)
}

/// Plan the upload of `view` of a texture `desc` whose memory is `len` bytes. `Err` is the
/// fallback reason (the SRV then samples the default texture).
pub fn plan_texture(desc: &ResourceDesc, view: Option<SrvView>, len: u64, detile: bool) -> Result<PlannedTexture, &'static str> {
    let c = plan_texture_cached(desc, view, len, detile)?;
    Ok(PlannedTexture {
        format: c.format,
        width: c.width,
        height: c.height,
        mips: c.mips,
        layers: c.layers,
        plan: (*c.plan).clone(),
        one_d: c.one_d,
    })
}

fn plan_texture_uncached(desc: &ResourceDesc, view: Option<SrvView>, detile: bool) -> Result<PlannedTexture, &'static str> {
    match desc.dimension {
        RESOURCE_DIMENSION_TEXTURE2D => {}
        RESOURCE_DIMENSION_TEXTURE3D => return Err("3d"),
        // TEXTURE1D: height 1, planned like a 2D texture (m6 p3h).
        2 => {}
        _ => return Err("not-texture"),
    }
    if desc.sample_desc.count > 1 {
        return Err("msaa");
    }
    let v = view.unwrap_or_else(|| SrvView::whole(desc));
    let total_slices = (desc.depth_or_array_size as u32).max(1);
    // Diagnosis switch `HAMLET_TEX_LEGACY=1`: only single-slice linear 2D views, as before 2C.
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LEGACY.get_or_init(|| std::env::var("HAMLET_TEX_LEGACY").is_ok_and(|v| v == "1"))
        && (v.dim != SRV_DIM_TEXTURE2D || g::SwMode::from_layout(desc.layout).is_some() || (view.is_none() && total_slices > 1))
    {
        return Err("legacy-switch");
    }
    let (first_slice, layers) = match v.dim {
        SRV_DIM_TEXTURE2D => (0, 1),
        SRV_DIM_TEXTURE2DARRAY => {
            let first = v.first_slice.min(total_slices - 1);
            let left = total_slices - first;
            (first, if v.array_size == 0 || v.array_size > left { left } else { v.array_size })
        }
        // m6 p3h: a cube is uploaded as its 6 (x cubes) faces; the presenter binds the
        // 2D-array view at the cube binding too.
        SRV_DIM_TEXTURECUBE | SRV_DIM_TEXTURECUBEARRAY => {
            let first = v.first_slice.min(total_slices - 1);
            let left = total_slices - first;
            let want = if v.array_size == 0 { 6 } else { v.array_size };
            if left < 6 {
                return Err("cube");
            }
            (first, want.min(left) / 6 * 6)
        }
        SRV_DIM_TEXTURE3D => return Err("3d"),
        SRV_DIM_TEXTURE2DMS | SRV_DIM_TEXTURE2DMSARRAY => return Err("msaa"),
        SRV_DIM_TEXTURE1D if desc.dimension == 2 => (0, 1),
        SRV_DIM_TEXTURE1DARRAY if desc.dimension == 2 => {
            let first = v.first_slice.min(total_slices - 1);
            let left = total_slices - first;
            (first, if v.array_size == 0 || v.array_size > left { left } else { v.array_size })
        }
        SRV_DIM_TEXTURE1D | SRV_DIM_TEXTURE1DARRAY => return Err("1d"),
        _ => return Err("view-dim"),
    };
    let format = if v.format != 0 { v.format } else { desc.format };
    let tf = hamlet_vk::textures::dxgi_texel_format(format).ok_or("format")?;
    let (bpb, block) = crate::resource::format_block_info(desc.format);
    if block != tf.block || bpb != tf.block_bytes {
        return Err("format-mismatch");
    }
    let total_mips = crate::resource::mip_count(desc).max(1);
    let first_mip = v.most_detailed.min(total_mips - 1);
    let left = total_mips - first_mip;
    let mips = if v.mip_levels == 0 || v.mip_levels > left { left } else { v.mip_levels };
    let width = (desc.width >> first_mip).max(1).min(u32::MAX as u64) as u32;
    let height = (desc.height >> first_mip).max(1);
    let tiled_mode = if detile { g::SwMode::from_layout(desc.layout) } else { None };
    let plan = match tiled_mode {
        Some(g::SwMode::S4KS) => surface_plan(desc, g::SwMode::S4KS, first_mip, mips, first_slice, layers)?,
        Some(mode) => tiled_plan(desc, mode, first_mip, mips, first_slice, layers)?,
        None => {
            let subs_total = total_mips * total_slices;
            let (fps, _) = crate::resource::copyable_footprints(desc, 0, subs_total, 0);
            let mut subs = Vec::with_capacity((mips * layers) as usize);
            for m in first_mip..first_mip + mips {
                for s in first_slice..first_slice + layers {
                    let (placed, info) = fps[(m + s * total_mips) as usize];
                    subs.push(LinearSub {
                        offset: placed.offset,
                        row_pitch: placed.footprint.row_pitch,
                        rows: info.num_rows.max(1),
                        row_bytes: info.row_size_in_bytes.min(u32::MAX as u64) as u32,
                    });
                }
            }
            UploadPlan::Linear(subs)
        }
    };
    Ok(PlannedTexture { format, width, height, mips, layers, plan, one_d: desc.dimension == 2 })
}

/// GFX10 bytes of a whole swizzled 2D surface (every slice), for sizing reads of views whose
/// memory size is not known (placed raw views). `None` for other layouts.
pub fn gfx10_surface_bytes(desc: &ResourceDesc) -> Option<u64> {
    let mode = g::SwMode::from_layout(desc.layout)?;
    if desc.dimension != RESOURCE_DIMENSION_TEXTURE2D {
        return None;
    }
    let (bpe, block) = crate::resource::format_block_info(desc.format);
    let eq = g::equation(mode, bpe, true)?;
    let (w, h) = g::element_extent(desc.width, desc.height, block);
    let l = g::layout_2d(&eq, w, h, crate::resource::mip_count(desc).max(1));
    Some(l.slice_bytes * (desc.depth_or_array_size as u64).max(1))
}

/// A 4 KiB-swizzled (`0x105`) texture laid out as one GFX10 surface from its base: slice `s`
/// at `s * slice_bytes`, mips in GFX10 order inside the slice (tail block first). Hamlet's XG
/// reports linear placement for these, so this is the console layout of the streamed bytes
/// (inferred; checked on screen).
fn surface_plan(desc: &ResourceDesc, mode: g::SwMode, first_mip: u32, mips: u32, first_slice: u32, layers: u32) -> Result<UploadPlan, &'static str> {
    let (bpe, block) = crate::resource::format_block_info(desc.format);
    let eq = g::equation(mode, bpe, true).ok_or("tiled-bpe")?;
    let (w_el, h_el) = g::element_extent(desc.width, desc.height, block);
    let layout = g::layout_2d(&eq, w_el, h_el, crate::resource::mip_count(desc).max(1));
    let mut subs = Vec::with_capacity((mips * layers) as usize);
    for m in first_mip..first_mip + mips {
        let place = layout.mips[m as usize];
        let (w_px, h_px) = ((desc.width >> m).max(1) as u32, (desc.height >> m).max(1));
        let (out_w, out_h) = (w_px.div_ceil(block), h_px.div_ceil(block));
        if out_w > place.w || out_h > place.h {
            return Err("tiled-odd-size");
        }
        for s in first_slice..first_slice + layers {
            subs.push(TiledSub { offset: s as u64 * layout.slice_bytes + place.offset, place, out_w, out_h });
        }
    }
    Ok(UploadPlan::Tiled { eq, subs })
}

fn tiled_plan(desc: &ResourceDesc, mode: g::SwMode, first_mip: u32, mips: u32, first_slice: u32, layers: u32) -> Result<UploadPlan, &'static str> {
    let (bpe, block) = crate::resource::format_block_info(desc.format);
    let eq = g::equation(mode, bpe, true).ok_or("tiled-bpe")?;
    let (w_el, h_el) = g::element_extent(desc.width, desc.height, block);
    let total_mips = crate::resource::mip_count(desc).max(1);
    let layout = g::layout_2d(&eq, w_el, h_el, total_mips);
    let tl = TileLayout::of(desc);
    let packed_bytes = tl.packed_tiles as u64 * g::BLOCK_BYTES;
    let mut subs = Vec::with_capacity((mips * layers) as usize);
    for m in first_mip..first_mip + mips {
        let place = layout.mips[m as usize];
        // The upload expects D3D's per-mip block counts; GFX10 uses ceil(W_el / 2^m), which
        // may include trailing tile padding on non-PoT BC mips (`out_w <= place.w`, `out_h <= place.h`).
        let (w_px, h_px) = ((desc.width >> m).max(1) as u32, (desc.height >> m).max(1));
        let (out_w, out_h) = (w_px.div_ceil(block), h_px.div_ceil(block));
        if out_w > place.w || out_h > place.h {
            return Err("tiled-odd-size");
        }
        for s in first_slice..first_slice + layers {
            let offset = if m < tl.n_std {
                if tl.standard.get(m as usize).map(|t| t.0) != Some(place.pitch_blocks) {
                    return Err("tiled-grid-mismatch");
                }
                tl.standard_start(m, s) as u64 * g::BLOCK_BYTES
            } else {
                // The packed region is the first `packed_tiles` blocks of the GFX10 slice.
                if place.offset + g::region_bytes(&place) > packed_bytes {
                    return Err("tiled-packed-mismatch");
                }
                tl.packed_start(s) as u64 * g::BLOCK_BYTES + place.offset
            };
            subs.push(TiledSub { offset, place, out_w, out_h });
        }
    }
    Ok(UploadPlan::Tiled { eq, subs })
}

/// CPU page map, fallback counters and texture-source totals.
#[derive(Default)]
pub struct TexSourceState {
    /// Destination page VA (64 KiB aligned) -> host address of the pool page mapped there
    /// (0 = mapped to the null page). Read concurrently by texture workers (`RwLock`).
    pages: RwLock<HashMap<u64, u64>>,
    /// Reverse of `pages` (m6 p3la): pool page host address -> destination page VAs mapped to
    /// it (non-constant mappings). Locked after `pages`.
    rev: Mutex<BTreeMap<u64, Vec<u64>>>,
    fallbacks: Mutex<BTreeMap<&'static str, u64>>,
    logged: Mutex<HashSet<u64>>,
    /// SRVs of depth resources served by the depth target's SRV view (prep H §2.2).
    pub depth_views: AtomicU64,
    pub array_views: AtomicU64,
    pub tiled_views: AtomicU64,
    pub page_views: AtomicU64,
    pub detile_errors: AtomicU64,
    pub page_gathers: AtomicU64,
    /// Pages of a gather that had no mapping (read as zeros).
    pub page_gather_holes: AtomicU64,
    pub tiled_dumps: AtomicU64,
    /// Content checks by outcome: unreadable source, unchanged, deferred (per-present cap).
    pub checks_unreadable: AtomicU64,
    pub checks_unchanged: AtomicU64,
    pub checks_deferred: AtomicU64,
    /// Tracked textures never checked yet (sampled at the report).
    pub unreadable_logged: AtomicU64,
}

/// Pages coalesced into one streaming hash buffer (256 KiB per worker thread).
const HASH_BUF_PAGES: usize = 4;
const HASH_BUF_BYTES: usize = HASH_BUF_PAGES * MAP_PAGE as usize;

thread_local! {
    static HASH_PAGE_BUF: std::cell::RefCell<Box<[u8; HASH_BUF_BYTES]>> =
        std::cell::RefCell::new(vec![0u8; HASH_BUF_BYTES].into_boxed_slice().try_into().unwrap());
}

/// Zero-allocation streaming [`crate::gpu::content_hash`] of contiguous host range
/// `[addr, addr + len)` (`None` unless the entire range is readable).
pub fn hash_host_range(addr: usize, len: usize) -> Option<u64> {
    if addr == 0 || len == 0 {
        return None;
    }
    let mut hasher = crate::gpu::ContentHasher::new(len);
    let ok = HASH_PAGE_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(HASH_BUF_BYTES);
            if !crate::sys::try_read_into(addr + off, &mut buf[..n]) {
                return false;
            }
            hasher.update(&buf[..n]);
            off += n;
        }
        true
    });
    ok.then(|| hasher.finish())
}

impl TexSourceState {
    /// Batched version of [`Self::record_mapping`]: locks `pages` and `rev` once for the entire
    /// `CopyPageMappingsBatchX` step slice instead of once per step.
    pub fn record_mappings_batch(&self, steps: &[(u64, u64, Option<u64>, bool)]) {
        if steps.is_empty() {
            return;
        }
        let mut m = self.pages.write().unwrap();
        let mut rev = self.rev.lock().unwrap();
        for &(dst_va, pages, src, constant) in steps {
            let base = dst_va & !(MAP_PAGE - 1);
            for k in 0..pages {
                let d = base + k * MAP_PAGE;
                let new = match src {
                    Some(s) => if constant { s } else { s + k * MAP_PAGE },
                    None => 0,
                };
                let old = m.insert(d, new).unwrap_or(0);
                if old == new {
                    continue;
                }
                if old != 0
                    && let Some(v) = rev.get_mut(&old)
                {
                    v.retain(|x| *x != d);
                    if v.is_empty() {
                        rev.remove(&old);
                    }
                }
                // A constant mapping (one source page behind many) is not indexed.
                if new != 0 && !constant {
                    rev.entry(new).or_default().push(d);
                }
            }
        }
    }

    /// Record `pages` mappings from `dst_va`: `src` is the first pool page's host address
    /// (`None` = unmap); `constant` maps every page to the same source page.
    pub fn record_mapping(&self, dst_va: u64, pages: u64, src: Option<u64>, constant: bool) {
        self.record_mappings_batch(&[(dst_va, pages, src, constant)]);
    }

    /// m6 p3la: the reserved GPU VA ranges `(va, bytes)` whose pool pages lie in host range
    /// `[addr, addr + len)` (a DirectStorage write into pool memory reaches the paged textures
    /// mapped there). Constant mappings are not found.
    pub fn mapped_vas_of_host(&self, addr: u64, len: u64) -> Vec<(u64, u64)> {
        let end = addr.saturating_add(len);
        let rev = self.rev.lock().unwrap();
        let mut out = Vec::new();
        for (&src, dsts) in rev.range(addr.saturating_sub(MAP_PAGE - 1)..end) {
            let (lo, hi) = (src.max(addr), (src + MAP_PAGE).min(end));
            if lo >= hi {
                continue;
            }
            for &d in dsts {
                out.push((d + (lo - src), hi - lo));
            }
        }
        out
    }

    pub fn mapped_pages(&self) -> usize {
        self.pages.read().unwrap().len()
    }

    /// Diagnosis (m6 p3j, unreadable log): the recorded mappings around `va`: nearest mapped
    /// page below / above, and mapped / null pages within `[lo, hi)`.
    pub fn mapping_context(&self, va: u64, lo: u64, hi: u64) -> String {
        let m = self.pages.read().unwrap();
        let (mut below, mut above, mut mapped, mut null) = (None::<u64>, None::<u64>, 0u64, 0u64);
        for (&d, &s) in m.iter() {
            if d >= lo && d < hi {
                if s != 0 {
                    mapped += 1;
                } else {
                    null += 1;
                }
            }
            if s == 0 {
                continue;
            }
            if d <= va {
                below = Some(below.map_or(d, |b: u64| b.max(d)));
            } else {
                above = Some(above.map_or(d, |a: u64| a.min(d)));
            }
        }
        format!("total={} below={:#x} above={:#x} in_resv mapped={mapped} null={null}", m.len(), below.unwrap_or(0), above.unwrap_or(0))
    }

    /// `(first page VA, page count)` covering `[va, va + len)`.
    fn page_span(va: u64, len: u64) -> (u64, u64) {
        let first = va & !(MAP_PAGE - 1);
        (first, (va + len.max(1)).div_ceil(MAP_PAGE) - first / MAP_PAGE)
    }

    /// `true` when any page of `[va, va + len)` has a non-null mapping.
    pub fn any_mapped(&self, va: u64, len: u64) -> bool {
        let (first, n) = Self::page_span(va, len);
        let m = self.pages.read().unwrap();
        (0..n).any(|k| m.get(&(first + k * MAP_PAGE)).is_some_and(|&s| s != 0))
    }

    /// Bytes `[va, va + len)` gathered from the pool pages mapped there (`va` need not be page
    /// aligned; unmapped pages read as zeros). `None` when no page is mapped.
    ///
    /// Consecutive pool pages are coalesced into one `try_read_into` syscall with per-page
    /// fallback on partial unreadability so error/hole semantics stay exact.
    pub fn gather(&self, va: u64, len: u64) -> Option<Vec<u8>> {
        let (first, n) = Self::page_span(va, len);
        let srcs: Vec<u64> = {
            let m = self.pages.read().unwrap();
            (0..n).map(|k| m.get(&(first + k * MAP_PAGE)).copied().unwrap_or(0)).collect()
        };
        if srcs.iter().all(|&s| s == 0) {
            return None;
        }
        self.page_gathers.fetch_add(1, Ordering::Relaxed);
        let mut out = vec![0u8; len as usize];
        let end = va + len;
        let mut k = 0usize;
        while k < srcs.len() {
            let src = srcs[k];
            let first_page = first + k as u64 * MAP_PAGE;
            if src == 0 {
                let (lo, hi) = (first_page.max(va), (first_page + MAP_PAGE).min(end));
                if lo < hi {
                    self.page_gather_holes.fetch_add(1, Ordering::Relaxed);
                }
                k += 1;
                continue;
            }
            let mut run_end = k + 1;
            while run_end < srcs.len()
                && srcs[run_end] != 0
                && srcs[run_end - 1].checked_add(MAP_PAGE) == Some(srcs[run_end])
            {
                run_end += 1;
            }
            let last_page = first + (run_end - 1) as u64 * MAP_PAGE;
            let (lo, hi) = (first_page.max(va), (last_page + MAP_PAGE).min(end));
            if lo < hi {
                let run_len = (hi - lo) as usize;
                let at = (lo - va) as usize;
                if !crate::sys::try_read_into((src + (lo - first_page)) as usize, &mut out[at..at + run_len]) {
                    if run_end - k == 1 {
                        out[at..at + run_len].fill(0);
                        self.page_gather_holes.fetch_add(1, Ordering::Relaxed);
                    } else {
                        for j in k..run_end {
                            let page = first + j as u64 * MAP_PAGE;
                            let (plo, phi) = (page.max(va), (page + MAP_PAGE).min(end));
                            if plo >= phi {
                                continue;
                            }
                            let pn = (phi - plo) as usize;
                            let pat = (plo - va) as usize;
                            if !crate::sys::try_read_into((srcs[j] + (plo - page)) as usize, &mut out[pat..pat + pn]) {
                                out[pat..pat + pn].fill(0);
                                self.page_gather_holes.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            k = run_end;
        }
        Some(out)
    }

    /// Zero-allocation streaming [`crate::gpu::content_hash`] of `[va, va + len)` across mapped
    /// pool pages (`None` when no page is mapped). Bit-identical to `gather(va, len).map(|b| content_hash(&b))`.
    pub fn hash_mapped(&self, va: u64, len: u64) -> Option<u64> {
        let (first, n) = Self::page_span(va, len);
        let srcs: Vec<u64> = {
            let m = self.pages.read().unwrap();
            (0..n).map(|k| m.get(&(first + k * MAP_PAGE)).copied().unwrap_or(0)).collect()
        };
        if srcs.iter().all(|&s| s == 0) {
            return None;
        }
        let mut hasher = crate::gpu::ContentHasher::new(len as usize);
        let end = va + len;
        HASH_PAGE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let mut k = 0usize;
            while k < srcs.len() {
                let src = srcs[k];
                let first_page = first + k as u64 * MAP_PAGE;
                if src == 0 {
                    let (lo, hi) = (first_page.max(va), (first_page + MAP_PAGE).min(end));
                    if lo < hi {
                        hasher.update_zeros((hi - lo) as usize);
                    }
                    k += 1;
                    continue;
                }
                let mut run_end = k + 1;
                while run_end < srcs.len()
                    && (run_end - k) < HASH_BUF_PAGES
                    && srcs[run_end] != 0
                    && srcs[run_end - 1].checked_add(MAP_PAGE) == Some(srcs[run_end])
                {
                    run_end += 1;
                }
                let last_page = first + (run_end - 1) as u64 * MAP_PAGE;
                let (lo, hi) = (first_page.max(va), (last_page + MAP_PAGE).min(end));
                if lo < hi {
                    let run_len = (hi - lo) as usize;
                    if crate::sys::try_read_into((src + (lo - first_page)) as usize, &mut buf[..run_len]) {
                        hasher.update(&buf[..run_len]);
                    } else if run_end - k == 1 {
                        hasher.update_zeros(run_len);
                    } else {
                        for j in k..run_end {
                            let page = first + j as u64 * MAP_PAGE;
                            let (plo, phi) = (page.max(va), (page + MAP_PAGE).min(end));
                            if plo >= phi {
                                continue;
                            }
                            let pn = (phi - plo) as usize;
                            if crate::sys::try_read_into((srcs[j] + (plo - page)) as usize, &mut buf[..pn]) {
                                hasher.update(&buf[..pn]);
                            } else {
                                hasher.update_zeros(pn);
                            }
                        }
                    }
                }
                k = run_end;
            }
        });
        Some(hasher.finish())
    }

    /// The pool memory behind `[va, va + len)` as `(host address, bytes)` runs in address order
    /// (consecutive pool pages merge into one run). `None` when any page of the range has no
    /// pool page mapped (m6 p3f: copies and index buffers in a GPU-only reservation).
    pub fn pool_segments(&self, va: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let (first, n) = Self::page_span(va, len);
        let m = self.pages.read().unwrap();
        let end = va + len;
        let mut out: Vec<(u64, u64)> = Vec::new();
        for k in 0..n {
            let page = first + k * MAP_PAGE;
            let src = m.get(&page).copied().filter(|&s| s != 0)?;
            let (lo, hi) = (page.max(va), (page + MAP_PAGE).min(end));
            let host = src + (lo - page);
            match out.last_mut() {
                Some((h, l)) if *h + *l == host => *l += hi - lo,
                _ => out.push((host, hi - lo)),
            }
        }
        Some(out)
    }

    /// Count one SRV that samples the default texture, logging the first one per resource.
    pub fn fallback(&self, res: u64, reason: &'static str, desc: Option<&ResourceDesc>) {
        hamlet_vk::pixel_watch::note_fallback(reason);
        *self.fallbacks.lock().unwrap().entry(reason).or_insert(0) += 1;
        let first = {
            let mut l = self.logged.lock().unwrap();
            l.len() < 4096 && l.insert(res)
        };
        if first {
            let text = desc.map(crate::services::desc_text).unwrap_or_default();
            static LINES: AtomicU64 = AtomicU64::new(0);
            if LINES.fetch_add(1, Ordering::Relaxed) < 96 {
                eprintln!("[hamlet-d3d12x] srv-fallback res={res:#x} reason={reason} {text}");
            }
            crate::services::diag_log(|| format!("srv-fallback res={res:#x} reason={reason} {text}"));
        }
    }

    pub fn fallback_counts(&self) -> BTreeMap<String, u64> {
        self.fallbacks.lock().unwrap().iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }
}

/// Texture / DirectStorage / input section of the d3d12 report.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TextureReport {
    /// SRVs that sample the default texture, by reason.
    pub srv_fallbacks: BTreeMap<String, u64>,
    pub depth_views: u64,
    pub array_views: u64,
    pub tiled_views: u64,
    pub page_mapped_views: u64,
    pub detile_errors: u64,
    pub cpu_mapped_pages: u64,
    pub page_gathers: u64,
    pub page_gather_holes: u64,
    pub tiled_dumps: u64,
    pub checks_unreadable: u64,
    pub checks_unchanged: u64,
    pub checks_deferred: u64,
    /// Tracked textures by state at the report: never uploaded / uploaded / last check failed.
    pub tracked_never_uploaded: u64,
    pub tracked_uploaded: u64,
    pub tracked_failed: u64,
    pub ds_chunk_cache_fills: u64,
    pub ds_chunk_cache_hits: u64,
    pub ds_chunk_cache_misses: u64,
    pub ds_chunk_cache_bytes: u64,
    pub ds_bcpack_neutral_fills: u64,
    pub ds_bcpack_decoded: u64,
    pub ds_chunk_clips_refused: u64,
    pub compute_compiles_with_code_va: u64,
    pub graphics_compiles_with_code_va: u64,
    pub auto_input_steps_seen: u64,
    pub auto_input_steps_missed: u64,
}

impl crate::D3D12XRuntime {
    pub fn texture_report(&self) -> TextureReport {
        let t = &self.texsrc;
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let ds = crate::services::ds_cache_stats();
        let (never, up, failed) = self.gpu.with_sampled(|s| {
            s.by_key.values().fold((0, 0, 0), |(n, u, f), t| (n + u64::from(t.uploads == 0), u + u64::from(t.uploads > 0), f + u64::from(t.failed)))
        });
        TextureReport {
            checks_unreadable: ld(&t.checks_unreadable),
            checks_unchanged: ld(&t.checks_unchanged),
            checks_deferred: ld(&t.checks_deferred),
            tracked_never_uploaded: never,
            tracked_uploaded: up,
            tracked_failed: failed,
            srv_fallbacks: t.fallback_counts(),
            depth_views: ld(&t.depth_views),
            array_views: ld(&t.array_views),
            tiled_views: ld(&t.tiled_views),
            page_mapped_views: ld(&t.page_views),
            detile_errors: ld(&t.detile_errors),
            cpu_mapped_pages: t.mapped_pages() as u64,
            page_gathers: ld(&t.page_gathers),
            page_gather_holes: ld(&t.page_gather_holes),
            tiled_dumps: ld(&t.tiled_dumps),
            ds_chunk_cache_fills: ds.fills,
            ds_chunk_cache_hits: ds.hits,
            ds_chunk_cache_misses: ds.misses,
            ds_chunk_cache_bytes: ds.bytes,
            ds_bcpack_neutral_fills: ds.bcpack_fills,
            ds_bcpack_decoded: ds.bcpack_decoded,
            ds_chunk_clips_refused: ds.clips_refused,
            compute_compiles_with_code_va: ld(&self.compute_cache.with_code_va),
            graphics_compiles_with_code_va: ld(&self.compile_cache.with_code_va),
            auto_input_steps_seen: crate::input::auto_presses_seen(),
            auto_input_steps_missed: crate::input::auto_steps_missed(),
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    /// m6 p3f: the pool memory behind a range of a GPU-only reservation.
    #[test]
    fn pool_segments_merge_consecutive_pool_pages() {
        let t = TexSourceState::default();
        let (dst, pool) = (0x6000_0000_0000u64, 0x7000_0000u64);
        t.record_mapping(dst, 2, Some(pool + 4 * MAP_PAGE), false);
        t.record_mapping(dst + 2 * MAP_PAGE, 1, Some(pool), false);
        assert_eq!(t.pool_segments(dst + 0x100, 0x200), Some(vec![(pool + 4 * MAP_PAGE + 0x100, 0x200)]));
        assert_eq!(t.pool_segments(dst + MAP_PAGE - 8, MAP_PAGE + 16), Some(vec![(pool + 5 * MAP_PAGE - 8, MAP_PAGE + 8), (pool, 8)]));
        assert_eq!(t.pool_segments(dst + 2 * MAP_PAGE, 2 * MAP_PAGE), None, "fourth page unmapped");
        assert_eq!(t.pool_segments(dst, 0), Some(Vec::new()));
        t.record_mapping(dst, 1, None, false);
        assert_eq!(t.pool_segments(dst, 16), None, "unmapped to the null page");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u64, h: u32, a: u16, mips: u16, format: u32, layout: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: RESOURCE_DIMENSION_TEXTURE2D,
            width: w,
            height: h,
            depth_or_array_size: a,
            mip_levels: mips,
            format,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            layout,
            ..Default::default()
        }
    }

    #[test]
    fn array_views_plan_every_layer_and_mip() {
        let d = desc(256, 256, 8, 9, 83, 0x100); // BC5, linear
        let len = crate::resource::allocation_info(&d).size_in_bytes;
        let p = plan_texture(&d, None, len, true).unwrap();
        assert_eq!((p.width, p.height, p.mips, p.layers), (256, 256, 9, 8));
        assert!(!p.plan.is_tiled());
        let v = SrvView { format: 0, dim: SRV_DIM_TEXTURE2DARRAY, most_detailed: 1, mip_levels: 2, first_slice: 3, array_size: 2, plane_slice: 0 };
        let p = plan_texture(&d, Some(v), len, true).unwrap();
        assert_eq!((p.width, p.mips, p.layers), (128, 2, 2));
        let UploadPlan::Linear(subs) = &p.plan else { unreachable!() };
        assert_eq!(subs.len(), 4);
        // Mip-major order: (mip1, s3), (mip1, s4), (mip2, s3), ...
        let (fps, _) = crate::resource::copyable_footprints(&d, 0, 72, 0);
        assert_eq!(subs[0].offset, fps[1 + 3 * 9].0.offset);
        assert_eq!(subs[1].offset, fps[1 + 4 * 9].0.offset);
        assert_eq!(subs[2].offset, fps[2 + 3 * 9].0.offset);
    }

    /// m6 p3h: `TEXTURE1D` resources (thousands of RGBA8 sRGB ramps per run read the default
    /// before) plan as height-1 textures flagged `one_d`, whole or through a 1D / 1D-array SRV.
    #[test]
    fn one_d_textures_plan_as_height_one() {
        let mut d = desc(129, 1, 1, 1, 29, 0x100);
        d.dimension = 2;
        let len = crate::resource::allocation_info(&d).size_in_bytes.max(4096);
        let p = plan_texture(&d, None, len, true).unwrap();
        assert!(p.one_d);
        assert_eq!((p.width, p.height, p.layers, p.mips), (129, 1, 1, 1));
        let bytes: Vec<u8> = [29u32, SRV_DIM_TEXTURE1D, 0, 0, 0, u32::MAX, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let v = SrvView::parse(&bytes).unwrap();
        assert_eq!((v.dim, v.first_slice, v.array_size), (SRV_DIM_TEXTURE1D, 0, 1));
        assert!(plan_texture(&d, Some(v), len, true).unwrap().one_d);
        assert_eq!(SrvView::whole(&d).dim, SRV_DIM_TEXTURE1D);
        // A 2D texture is never planned as 1D.
        assert!(!plan_texture(&desc(64, 64, 1, 1, 28, 0x100), None, 1 << 20, true).unwrap().one_d);
    }

    #[test]
    fn unsupported_views_name_their_reason() {
        let d = desc(64, 64, 6, 1, 28, 0x100);
        let len = 1 << 20;
        // m6 p3h: a cube view of 6 slices plans as a 6-layer array; fewer slices cannot.
        let cube = SrvView { dim: SRV_DIM_TEXTURECUBE, first_slice: 0, array_size: 6, ..SrvView::whole(&d) };
        assert_eq!(plan_texture(&d, Some(cube), len, true).map(|p| p.layers), Ok(6));
        let flat = desc(64, 64, 1, 1, 28, 0x100);
        assert_eq!(plan_texture(&flat, Some(cube), len, true).map(|p| p.layers), Err("cube"));
        assert_eq!(plan_texture(&desc(64, 64, 1, 1, 0, 0x100), None, len, true), Err("format"));
        assert_eq!(plan_texture(&d, None, 16, true), Err("range"));
        let ms = ResourceDesc { sample_desc: SampleDesc { count: 4, quality: 0 }, ..d };
        assert_eq!(plan_texture(&ms, None, len, true), Err("msaa"));
    }

    #[test]
    fn tiled_array_follows_hamlet_tile_placement() {
        // BC7 512x512x32, 10 mips at 0x10A: 6 tiles per slice (mip0 2x2, mip1 1, tail 1).
        let d = desc(512, 512, 32, 10, 98, 0x10A);
        let len = crate::resource::allocation_info(&d).size_in_bytes;
        assert_eq!(len, 0xC00000);
        let p = plan_texture(&d, None, len, true).unwrap();
        assert_eq!((p.mips, p.layers), (10, 32));
        let UploadPlan::Tiled { subs, .. } = &p.plan else { panic!("not tiled") };
        let tl = TileLayout::of(&d);
        // Tail first: (mip 0, slice 1) at slice 1's tile 2; (mip 1, slice 0) at tile 1 after
        // the tail; (mip 2, slice 0) is in the packed tail at tile 0 (the GFX10 surface order).
        assert_eq!(subs[1].offset, tl.standard_start(0, 1) as u64 * 65536);
        assert_eq!(subs[1].offset, (6 + 2) * 65536);
        assert_eq!(subs[32].offset, 65536);
        assert_eq!(subs[64].offset, tl.packed_start(0) as u64 * 65536);
        assert_eq!(subs[64].offset, 0);
        assert_eq!(subs[64].place.tail, Some((32, 0)));
        // Packing produces exactly the Vulkan mip-major size.
        let raw = vec![0x5Au8; len as usize];
        let packed = p.plan.pack(&raw).unwrap();
        let tf = hamlet_vk::textures::dxgi_texel_format(98).unwrap();
        assert_eq!(packed.len(), hamlet_vk::textures::packed_chain_bytes(tf, 512, 512, 10, 32));
        // HAMLET_DETILE=0 semantics: the linear plan.
        assert!(!plan_texture(&d, None, len, false).unwrap().plan.is_tiled());
    }

    #[test]
    fn tiled_upload_detiles_known_texels() {
        // BC1 256x256x2, 9 mips at 0x10A: every mip in the one tail block of each slice.
        let d = desc(256, 256, 2, 9, 71, 0x10A);
        let len = crate::resource::allocation_info(&d).size_in_bytes;
        let p = plan_texture(&d, None, len, true).unwrap();
        let eq = g::equation(g::SwMode::S64KD, 8, true).unwrap();
        // Write block (5, 9) of mip 0, slice 1 at its GFX10 address (spec golden 0x8458).
        let mut raw = vec![0u8; len as usize];
        let tl = TileLayout::of(&d);
        let base = tl.packed_start(1) as usize * 65536;
        assert_eq!(eq.offset(5 + 64, 9), 0x8458);
        raw[base + 0x8458..base + 0x8460].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let packed = p.plan.pack(&raw).unwrap();
        // Mip 0 of slice 1 starts after mip 0 of slice 0 (64x64 blocks * 8 bytes).
        let at = 64 * 64 * 8 + (9 * 64 + 5) * 8;
        assert_eq!(&packed[at..at + 8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn page_gather_reads_mapped_pages() {
        let st = TexSourceState::default();
        let page = vec![7u8; MAP_PAGE as usize];
        let va = 0x7_0000_0000u64;
        assert!(st.gather(va, 2 * MAP_PAGE).is_none());
        st.record_mapping(va + MAP_PAGE, 1, Some(page.as_ptr() as u64), false);
        let g = st.gather(va, 2 * MAP_PAGE).unwrap();
        assert!(g[..MAP_PAGE as usize].iter().all(|&b| b == 0));
        assert!(g[MAP_PAGE as usize..].iter().all(|&b| b == 7));
        assert_eq!(st.page_gather_holes.load(Ordering::Relaxed), 1, "the unmapped first page");
        // An unaligned read across the page boundary.
        let g = st.gather(va + MAP_PAGE - 16, 32).unwrap();
        assert_eq!(&g[..16], &[0; 16]);
        assert_eq!(&g[16..], &[7; 16]);
        st.record_mapping(va + MAP_PAGE, 1, None, false);
        assert!(!st.any_mapped(va, 2 * MAP_PAGE));
    }

    #[test]
    fn texsrc_hash_mapped_matches_gather_content_hash() {
        let st = TexSourceState::default();
        let p0: Vec<u8> = (0..MAP_PAGE as usize).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8).collect();
        let p2: Vec<u8> = (0..MAP_PAGE as usize).map(|i| ((i.wrapping_mul(17).wrapping_add(13)) & 0xFF) as u8).collect();
        let va = 0x8_0000_0000u64;
        assert!(st.hash_mapped(va, 3 * MAP_PAGE).is_none());
        // Map pages 0 and 2, leaving page 1 as an unmapped hole.
        st.record_mapping(va, 1, Some(p0.as_ptr() as u64), false);
        st.record_mapping(va + 2 * MAP_PAGE, 1, Some(p2.as_ptr() as u64), false);

        for &(off, len) in &[
            (0u64, 3 * MAP_PAGE),
            (13, 3 * MAP_PAGE - 29),
            (MAP_PAGE - 37, 2 * MAP_PAGE + 11),
            (MAP_PAGE + 100, MAP_PAGE),
            (2 * MAP_PAGE + 5, 1023),
        ] {
            let g = st.gather(va + off, len).unwrap();
            let h = st.hash_mapped(va + off, len).unwrap();
            assert_eq!(h, crate::gpu::content_hash(&g), "hash_mapped mismatch off={off} len={len}");
        }
        // Contiguous host range helper matches content_hash too.
        assert_eq!(hash_host_range(p0.as_ptr() as usize, p0.len()), Some(crate::gpu::content_hash(&p0)));
        assert_eq!(hash_host_range(p0.as_ptr() as usize + 7, 1337), Some(crate::gpu::content_hash(&p0[7..7 + 1337])));
    }

    #[test]
    fn srv_desc_parse_and_variant() {
        let mut b = [0u8; 40];
        b[0..4].copy_from_slice(&98u32.to_le_bytes());
        b[4..8].copy_from_slice(&5u32.to_le_bytes());
        b[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        b[28..32].copy_from_slice(&32u32.to_le_bytes());
        let v = SrvView::parse(&b).unwrap();
        assert_eq!((v.dim, v.first_slice, v.array_size), (5, 0, 32));
        let d = desc(512, 512, 32, 10, 98, 0x10A);
        assert_eq!(v.variant(&d), 0);
        let sub = SrvView { first_slice: 4, array_size: 1, ..v };
        assert_ne!(sub.variant(&d), 0);
    }

    #[test]
    fn plan_texture_cache_and_touch_sampled_fast_hit() {
        let d = desc(512, 512, 1, 5, 98, 0x10A);
        let v = SrvView::whole(&d);
        let len = 4 << 20;
        let a = plan_texture_cached(&d, Some(v), len, true).unwrap();
        let b = plan_texture_cached(&d, Some(v), len, true).unwrap();
        assert!(Arc::ptr_eq(&a, &b), "second call should hit plan_cache and return same Arc");
        // Smaller len fails range check without polluting the cached plan.
        assert_eq!(plan_texture_cached(&d, Some(v), 16, true), Err("range"));
        let c = plan_texture_cached(&d, Some(v), len, true).unwrap();
        assert!(Arc::ptr_eq(&a, &c));

        // touch_sampled_fast hits on matching shape_sig and misses on changed shape_sig.
        let gpu = crate::gpu::GpuMemory::default();
        let loc = 0x2000_0000u64;
        let t = crate::device::sampled_texture(loc, None, &d, Some(v), loc, len).unwrap();
        let sig = shape_sig(&d, Some(v), detile_enabled());
        assert_eq!(t.shape_sig, sig);
        let idx = gpu.track_sampled(t);
        assert_ne!(idx, 0);
        assert_eq!(gpu.touch_sampled_fast(loc, loc, sig, 42), Some(idx));
        let d2 = desc(256, 256, 1, 5, 98, 0x10A);
        let sig2 = shape_sig(&d2, Some(v), detile_enabled());
        assert_ne!(sig, sig2);
        assert_eq!(gpu.touch_sampled_fast(loc, loc, sig2, 43), None);
        // Non-default view at the same location gets its own variant-tagged key without shape_replaces.
        let sub_v = SrvView { most_detailed: 1, mip_levels: 2, ..v };
        let sub_key = loc | (sub_v.variant(&d) << 48);
        assert_ne!(sub_key, loc);
        let t_sub = crate::device::sampled_texture(sub_key, None, &d, Some(sub_v), loc, len).unwrap();
        let sig_sub = shape_sig(&d, Some(sub_v), detile_enabled());
        let idx_sub = gpu.track_sampled(t_sub);
        assert_ne!(idx_sub, 0);
        assert_ne!(idx_sub, idx);
        assert_eq!(gpu.shape_replaces.load(Ordering::Relaxed), 0);
        assert_eq!(gpu.touch_sampled_fast(sub_key, loc, sig_sub, 44), Some(idx_sub));
        assert_eq!(gpu.touch_sampled_fast(loc, loc, sig, 45), Some(idx));
        assert_eq!(gpu.touch_sampled_fast(sub_key, loc + 0x1000, sig_sub, 46), None);
    }

    #[test]
    fn fast_detile_matches_reference_across_modes_bpes_and_odd_sizes() {
        let modes = [
            (g::SwMode::S64KD, true),
            (g::SwMode::S64KD, false),
            (g::SwMode::S64KS, true),
            (g::SwMode::S4KS, true),
        ];
        for (mode, rbplus) in modes {
            for bpe in [1u32, 2, 4, 8, 16] {
                let eq = g::equation(mode, bpe, rbplus).unwrap();
                for &(w_el, h_el, mips) in &[(131u32, 67u32, 5u32), (37, 29, 4), (256, 128, 6)] {
                    let layout = g::layout_2d(&eq, w_el, h_el, mips);
                    let raw: Vec<u8> = (0..layout.slice_bytes as usize)
                        .map(|i| ((i.wrapping_mul(131) ^ (i >> 5).wrapping_mul(17)) & 0xFF) as u8)
                        .collect();
                    for (m, place) in layout.mips.iter().enumerate() {
                        let region = &raw[place.offset as usize..];
                        let mut ref_out = Vec::new();
                        g::detile_mip(region, &eq, place, &mut ref_out).unwrap();
                        let mut fast_out = vec![0xAAu8; ref_out.len()];
                        detile_mip_into(region, &eq, place, place.w, place.h, &mut fast_out).unwrap();
                        assert_eq!(
                            fast_out, ref_out,
                            "detile mismatch mode={mode:?} rbplus={rbplus} bpe={bpe} {w_el}x{h_el} mip={m}"
                        );
                    }
                    // Short source must fail identically.
                    let p0 = &layout.mips[0];
                    let region_len = g::region_bytes_of(&eq, p0) as usize;
                    let mut out = vec![0u8; p0.w as usize * p0.h as usize * bpe as usize];
                    assert!(detile_mip_into(&raw[..region_len - 1], &eq, p0, p0.w, p0.h, &mut out).is_none());
                }
            }
        }
    }

    #[test]
    fn parallel_gather_and_pack_matches_single_threaded_parity() {
        let st = TexSourceState::default();
        // Mix of tiled (0x10A BC7/BC1/RGBA8, 0x109 BC7, 0x105 BC1) and linear textures.
        let specs: &[(u64, u32, u16, u16, u32, u32)] = &[
            (512, 512, 1, 9, 98, 0x10A),  // BC7 0x10A (~384 KiB)
            (256, 256, 2, 9, 71, 0x10A),  // BC1 array 0x10A
            (192, 128, 1, 5, 28, 0x10A),  // RGBA8 0x10A
            (256, 256, 1, 5, 98, 0x109),  // BC7 0x109
            (128, 256, 1, 5, 71, 0x105),  // BC1 0x105 (4 KiB swizzle)
            (128, 96, 1, 3, 28, 0x100),   // Linear RGBA8 (row_pitch padded)
            (64, 64, 1, 1, 65, 0x100),    // Linear R8
            (320, 192, 1, 4, 83, 0x10A),  // BC5 0x10A
        ];
        // Back every texture with paged pool memory (contiguous multi-page runs + one hole).
        let mut backing: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
        let mut items: Vec<(u64, u64, UploadPlan)> = Vec::with_capacity(specs.len());
        for (idx, &(w, h, a, mips, fmt, layout)) in specs.iter().enumerate() {
            let d = desc(w, h, a, mips, fmt, layout);
            let len = crate::resource::allocation_info(&d)
                .size_in_bytes
                .max(gfx10_surface_bytes(&d).unwrap_or(0))
                .max(MAP_PAGE);
            let planned = plan_texture(&d, None, len, true).unwrap();
            let span = planned.plan.span().max(1);
            let pages = span.div_ceil(MAP_PAGE);
            let buf: Vec<u8> = (0..(pages * MAP_PAGE) as usize)
                .map(|i| (((i.wrapping_mul(37 + idx * 11)) ^ (i >> 8)) & 0xFF) as u8)
                .collect();
            let va = 0x9_0000_0000u64 + (idx as u64) * 0x1000_0000;
            // Map all pages contiguously, except leave page 1 unmapped on item 1 to test holes.
            if idx == 1 && pages >= 2 {
                st.record_mapping(va, 1, Some(buf.as_ptr() as u64), false);
                if pages > 2 {
                    st.record_mapping(va + 2 * MAP_PAGE, pages - 2, Some(buf.as_ptr() as u64 + 2 * MAP_PAGE), false);
                }
            } else {
                st.record_mapping(va, pages, Some(buf.as_ptr() as u64), false);
            }
            backing.push(buf);
            items.push((va, span, planned.plan));
        }

        // Single-threaded reference (also verifies coalesced hash_mapped matches gather).
        let mut seq_packed: Vec<Vec<u8>> = Vec::with_capacity(items.len());
        for (va, span, plan) in &items {
            let raw = st.gather(*va, *span).unwrap();
            assert_eq!(st.hash_mapped(*va, *span), Some(crate::gpu::content_hash(&raw)));
            let packed = plan.pack(&raw).unwrap();
            assert_eq!(packed.len(), plan.packed_bytes());
            // Verify tiled plans match g::detile_mip byte-for-byte.
            if let UploadPlan::Tiled { eq, subs } = plan {
                let mut ref_bytes = Vec::new();
                for s in subs {
                    g::detile_mip(&raw[s.offset as usize..], eq, &s.place, &mut ref_bytes).unwrap();
                }
                assert_eq!(packed, ref_bytes);
            }
            seq_packed.push(packed);
        }

        // Parallel gather + pack in descending-size LPT order across the texture worker pool.
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_unstable_by(|&a, &b| items[b].1.cmp(&items[a].1));
        let slots: Vec<Mutex<Option<Vec<u8>>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();
        crate::bvh::parallel_run_tex(4, order.len(), &|k| {
            let i = order[k];
            let (va, span, ref plan) = items[i];
            let raw = st.gather(va, span).unwrap();
            let packed = plan.pack(&raw).unwrap();
            *slots[i].lock().unwrap() = Some(packed);
        });
        let par_packed: Vec<Vec<u8>> = slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
        assert_eq!(par_packed, seq_packed, "parallel gather+pack must match single-threaded output byte-for-byte");
        drop(backing);
    }

    #[test]
    fn tiled_odd_size_non_pot_bc7_packs_and_detiles_cleanly() {
        // 512x1056 BC7 (fmt=98), 8 mips, SW_4KB_S (0x105): mips 6 & 7 have GFX10 place.h > d3d out_h.
        let d = desc(512, 1056, 1, 8, 98, 0x105);
        let len = crate::resource::allocation_info(&d)
            .size_in_bytes
            .max(gfx10_surface_bytes(&d).unwrap());
        let p = plan_texture(&d, None, len, true).expect("512x1056 BC7 mips=8 layout=0x105 must plan cleanly");
        assert_eq!((p.width, p.height, p.mips, p.layers, p.format), (512, 1056, 8, 1, 98));
        let tf = hamlet_vk::textures::dxgi_texel_format(98).unwrap();
        let expected_bytes = hamlet_vk::textures::packed_chain_bytes(tf, 512, 1056, 8, 1);
        assert_eq!(p.plan.packed_bytes(), expected_bytes);

        let UploadPlan::Tiled { ref eq, ref subs } = p.plan else { panic!("expected tiled plan") };
        assert_eq!(subs.len(), 8);
        assert_eq!((subs[6].out_w, subs[6].out_h, subs[6].place.w, subs[6].place.h), (2, 4, 2, 5));
        assert_eq!((subs[7].out_w, subs[7].out_h, subs[7].place.w, subs[7].place.h), (1, 2, 1, 3));

        let raw: Vec<u8> = (0..p.plan.span() as usize)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 6).wrapping_mul(29)) & 0xFF) as u8)
            .collect();
        let packed = p.plan.pack(&raw).expect("pack must succeed on non-PoT BC7");
        assert_eq!(packed.len(), expected_bytes);

        // Verify every detiled BC7 block in 0..out_w x 0..out_h matches GFX10 element_offset.
        let bpe = eq.bpe() as usize;
        let mut pos = 0usize;
        for (m, s) in subs.iter().enumerate() {
            let region = &raw[s.offset as usize..];
            for y in 0..s.out_h {
                for x in 0..s.out_w {
                    let src_off = g::element_offset(eq, &s.place, x, y) as usize;
                    assert_eq!(
                        &packed[pos..pos + bpe],
                        &region[src_off..src_off + bpe],
                        "mismatch at mip={m} ({x}, {y})"
                    );
                    pos += bpe;
                }
            }
        }
        assert_eq!(pos, expected_bytes);

        // Also verify non-tail cropped detile_mip_into matches reference detile_mip cropped to out_w x out_h.
        let p0 = &subs[0].place;
        assert!(p0.tail.is_none());
        let region0 = &raw[subs[0].offset as usize..];
        let mut ref_full = Vec::new();
        g::detile_mip(region0, eq, p0, &mut ref_full).unwrap();
        let (cw, ch) = (p0.w - 3, p0.h - 2);
        let mut cropped = vec![0xCCu8; cw as usize * ch as usize * bpe];
        detile_mip_into(region0, eq, p0, cw, ch, &mut cropped).unwrap();
        for y in 0..ch as usize {
            let ref_off = y * p0.w as usize * bpe;
            let dst_off = y * cw as usize * bpe;
            assert_eq!(&cropped[dst_off..dst_off + cw as usize * bpe], &ref_full[ref_off..ref_off + cw as usize * bpe]);
        }
        // Requesting larger than place must return None.
        let mut too_big = vec![0u8; (p0.w as usize + 1) * p0.h as usize * bpe];
        assert!(detile_mip_into(region0, eq, p0, p0.w + 1, p0.h, &mut too_big).is_none());
    }
}
