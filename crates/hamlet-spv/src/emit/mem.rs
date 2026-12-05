//! Descriptor-based memory and image access.
//!
//! **Buffers** (`s_buffer_load_*`, `MUBUF`, `MTBUF`) go through Hamlet's guest-memory BDA
//! model: the 128-bit buffer descriptor held in four SGPRs supplies a 48-bit guest base
//! address (`dword0 | (dword1 & 0xFFFF) << 32`) and an element stride (`dword1[29:16]`);
//! the effective guest address is translated through the page table (when enabled) and
//! accessed with `PhysicalStorageBuffer64` loads / stores. `MTBUF` decodes the element per
//! the instruction's GFX10 buffer format.
//!
//! **Images** (`MIMG`) use descriptor-indexed bindings in set
//! [`RESOURCE_DESCRIPTOR_SET`]: one runtime array per image shape, plus one sampler
//! array. The array index is the first dword of the guest descriptor (`s[srsrc]` for the
//! image, `s[ssamp]` for the sampler), which the Hamlet D3D12 layer fills with its host
//! handle index when it writes guest descriptor tables. Images are declared with a float
//! sampled type; integer-format resources are a runtime-layer concern.
//!
//! **Samplers** come in two forms. A sampler descriptor loaded from memory carries the host
//! sampler index in its first dword; the index is range-checked against
//! [`SAMPLER_ARRAY_SLOTS`] and anything outside reads [`INLINE_SAMPLER_SLOT`]. An *immediate*
//! sampler has its four hardware sampler-state dwords written into the SGPRs by constant
//! scalar moves; those dwords are not an index. Such a sample uses [`INLINE_SAMPLER_SLOT`]
//! and the four dwords are reported in `inline_samplers` so the runtime can create the exact
//! sampler later.

use super::*;
use hamlet_rdna::{BufFormat, BufNumeric, MimgDim, MimgInst, MimgOp, MtbufOp, MubufOp};

/// Descriptor set holding the descriptor-indexed image / sampler arrays
/// (set 0 keeps the Milestone 1 bindings: the ray-query TLAS).
pub const RESOURCE_DESCRIPTOR_SET: u32 = 1;
/// Binding of the sampler array in [`RESOURCE_DESCRIPTOR_SET`].
pub const SAMPLER_BINDING: u32 = 16;
/// Number of slots the runtime provides in the sampler array. A sampler index at or above
/// this is replaced by [`INLINE_SAMPLER_SLOT`], so no sample can index out of bounds.
pub const SAMPLER_ARRAY_SLOTS: u32 = 256;
/// Slots per sampled-image binding (`hamlet-vk` `MAX_SAMPLED_IMAGES`). An image index at or
/// above this reads slot 0 (the runtime's default image) instead of indexing past the array:
/// an out-of-range index is undefined behaviour, and on RDNA 3 it fetched a garbage image
/// descriptor whose base address faulted the GPU (phase 3A-1).
/// (m6 p3g: 4,096 -> 16,384. Run `r3` had 2,689 sampled textures, 634 UAV images and the
/// render targets alive at once; the 3,840 frontend indices ran out and 600 later views read
/// the white default texture.)
/// (m6 p3h: 16,384 -> 65,536. During loading the title tracks about 15,000 small placed
/// textures (mostly 16xN RGBA16F) plus the targets; the streamed 3D material textures created
/// afterwards found the range full and read the default: 2,214 `exhausted` views in 3G `r4`.)
/// (m7v2 p4a: 65,536 -> 131,072. Extended gameplay beyond `f=2000` reached ~63.6k live +
/// unmapped texture keys, hitting the 65,536 ceiling once blind idle eviction was removed.)
pub const SAMPLED_IMAGE_ARRAY_SLOTS: u32 = 131072;
/// Slots per storage-image binding (`hamlet-vk` `MAX_STORAGE_IMAGES`), checked the same way.
pub const STORAGE_IMAGE_ARRAY_SLOTS: u32 = 4096;
/// Upper half of each storage-image binding (`hamlet-vk` `ATOMIC64_STORAGE_OFFSET`) holds the
/// `R64_UINT` twin view of `0..ATOMIC64_STORAGE_OFFSET` for 64-bit `image_atomic_*`.
pub const ATOMIC64_STORAGE_OFFSET: u32 = STORAGE_IMAGE_ARRAY_SLOTS / 2;
/// Diagnostics-buffer layout of the out-of-range image index report (`diag_bda` + offset,
/// u32 each): count, then the first hit's shader id, pc, index and binding.
pub const DIAG_IMAGE_OOB_COUNT: u64 = 32;
pub const DIAG_IMAGE_OOB_SHADER: u64 = 36;
pub const DIAG_IMAGE_OOB_PC: u64 = 40;
pub const DIAG_IMAGE_OOB_INDEX: u64 = 44;
pub const DIAG_IMAGE_OOB_BINDING: u64 = 48;
/// Diagnostics-buffer layout of the CFG iteration-guard report (u32 each): invocations that
/// stopped on the guard, then the first one's shader id and CFG block.
pub const DIAG_CFG_GUARD_COUNT: u64 = 52;
pub const DIAG_CFG_GUARD_SHADER: u64 = 56;
pub const DIAG_CFG_GUARD_BLOCK: u64 = 60;
/// Diagnostics-buffer layout of the stray-store report (u32 each): stores that went to the
/// write sink (guard page, outside the alias space, or an unmapped page), then the first one's
/// shader id and guest address (low, high).
pub const DIAG_STRAY_STORE_COUNT: u64 = 64;
pub const DIAG_STRAY_STORE_SHADER: u64 = 68;
pub const DIAG_STRAY_STORE_VA_LO: u64 = 72;
pub const DIAG_STRAY_STORE_VA_HI: u64 = 76;
/// Same layout for stores into adopted title memory (count, shader id, guest VA low / high).
pub const DIAG_ADOPTED_STORE_COUNT: u64 = 80;
/// Same layout for buffer stores dropped by the range check (count, shader id, descriptor
/// base low / high).
pub const DIAG_OOB_STORE_COUNT: u64 = 96;
/// Same layout for stores into the watched first alias region (the title's CPU command memory,
/// page-table tag bit 1; m6 p3c spec §2.4 C4): count, shader id, guest VA low / high.
pub const DIAG_CMDMEM_STORE_COUNT: u64 = 112;
/// Guest pages never handed out (`hamlet-vk` `GUARD_PAGES`): stores there go to the sink.
pub const STORE_GUARD_PAGES: u32 = 256;
/// First page of the poison window (`hamlet-vk` `HIGH_GUARD_FIRST`): pages from here to the end
/// of the 4 GiB alias space are never handed out either, and stores there go to the sink.
pub const STORE_HIGH_GUARD_FIRST: u32 = 0xF000;
/// Page entries of the guest page table (`hamlet-vk` `TABLE_PAGES`): the 4 GiB low space plus
/// the high window of virtual regions (m6 p3f). The write-sink and zero-page entries follow at
/// `[GUEST_TABLE_PAGES]` and `[GUEST_TABLE_PAGES + 1]`.
pub const GUEST_TABLE_PAGES: u32 = 1 << 20;
/// First page of the high window (`hamlet-vk` `HIGH_FIRST`): pages from here to the end of the
/// table translate (and take stores) like low-space pages above the guard band.
pub const GUEST_HIGH_FIRST: u32 = 1 << 16;
/// Sampler-array slot used for immediate samplers and for out-of-range indices: the
/// runtime's always-valid default sampler.
pub const INLINE_SAMPLER_SLOT: u32 = 0;
/// Depth-compare instructions (`*_c`) sample through the twin at `index + 128` of a
/// sampler index below 128: the runtime creates that twin with `compareEnable` and the
/// sampler's comparison function, so non-compare sampling stays defined.
pub const COMPARE_SAMPLER_OFFSET: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceKind {
    /// Runtime array of sampled images (`OpImageSample*`, `OpImageFetch`, `OpImageGather`).
    SampledImage,
    /// Runtime array of storage images (`OpImageWrite`).
    StorageImage,
    /// Runtime array of samplers.
    Sampler,
}

/// One descriptor binding declared by an emitted module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBinding {
    pub set: u32,
    pub binding: u32,
    pub kind: ResourceKind,
    /// Image shape (`None` for samplers). Sampled images use binding
    /// `dim.to_bits()`, storage images `8 + dim.to_bits()`.
    pub dim: Option<MimgDim>,
}

#[derive(Clone, Copy)]
struct ImageArray {
    var: u32,
    ty_image: u32,
    ty_ptr_elem: u32,
}

/// Cached decoded buffer-descriptor fields within an SSA basic block (valid only while `ssa_active`).
#[derive(Clone, Copy, Default)]
struct BbBufFields {
    /// `(d1 >> 16) & 0x3FFF`
    stride: Option<u32>,
    /// `stride == 0`
    no_stride: Option<u32>,
    /// `(d3 >> 28) & 3`
    oob_sel: Option<u32>,
    /// `oob_sel == 0`
    is0: Option<u32>,
    /// `oob_sel == 1`
    is1: Option<u32>,
    /// `oob_sel == 2`
    is2: Option<u32>,
    /// `num_records != 0`
    num_nz: Option<u32>,
    /// `is2 || num_nz` (full range check for `!idxen && !offen && offset == 0`)
    zero_off_ok: Option<u32>,
}

/// Lazily declared types and descriptor bindings.
#[derive(Default)]
pub(super) struct ResourceState {
    vec_types: HashMap<(u32, u32), u32>,
    ptr_types: HashMap<(u32, u32), u32>,
    images: Vec<(ResourceBinding, ImageArray)>,
    sampler: Option<ImageArray>,
    sampled_image_types: HashMap<u32, u32>,
    /// Immediate sampler descriptors in order of first use.
    inline_samplers: Vec<[u32; 4]>,
    /// `R32ui` aliases of storage-image bindings used by 32-bit image atomics.
    atomic_images: Vec<(MimgDim, ImageArray)>,
    /// `R64ui` aliases of storage-image bindings used by 64-bit image atomics.
    atomic64_images: Vec<(MimgDim, ImageArray)>,
    /// Bindings only an alias declares (reported like the plain image arrays).
    extra_bindings: Vec<ResourceBinding>,
    /// Outlined loop-hoisted multi-dword load helpers: `n -> (fn_id, ret_ty)`
    /// (`ret_ty` is `ty_u32` for `n == 1`, `[u32; n]` for `n >= 2`).
    hoisted_load_dword_fns: HashMap<u32, (u32, u32)>,
    /// Outlined loop-hoisted 1-byte load helper.
    hoisted_load_u8_fn: Option<u32>,
    /// Outlined loop-hoisted 2-byte load helper.
    hoisted_load_u16_fn: Option<u32>,
    /// Outlined loop-hoisted multi-dword store helpers: `n -> fn_id`.
    hoisted_store_dword_fns: HashMap<u32, u32>,
    /// Outlined loop-hoisted sub-dword store helpers: `bytes -> fn_id` (`bytes` in 1, 2).
    hoisted_store_sub_fns: HashMap<u8, u32>,
    /// Intra-BB SSA-keyed CSE caches (read/inserted ONLY while `ssa_active && fast_codegen`,
    /// cleared on every SSA flush/suspend and defensively before any `OP_LABEL` in `mem.rs`).
    /// Maps SSA `(d0, d1)` -> 48-bit buffer base VA (`u64`).
    bb_buf_base: HashMap<(u32, u32), u32>,
    /// Maps `(d1, d2, d3, hoisted)` -> lazily cached buffer range-check / stride fields.
    bb_buf_fields: HashMap<(u32, u32, u32, bool), BbBufFields>,
    /// Maps SSA `[d0, d1, d2]` (the 3 words read by `sampler_slot_index`) -> bindless slot (`u32`).
    bb_sampler_slot: HashMap<[u32; 3], u32>,
    /// Maps `(d0, mode)` (`T#` word 0; mode 0 = sampled, 1 = storage, 2 = atomic64) -> slot (`u32`).
    bb_image_slot: HashMap<(u32, u8), u32>,
}

impl ResourceState {
    pub(super) fn clear_bb_cse(&mut self) {
        self.bb_buf_base.clear();
        self.bb_buf_fields.clear();
        self.bb_sampler_slot.clear();
        self.bb_image_slot.clear();
    }
    pub(super) fn bindings(&self) -> Vec<ResourceBinding> {
        let mut out: Vec<ResourceBinding> = self.images.iter().map(|(b, _)| *b).collect();
        for b in &self.extra_bindings {
            if !out.contains(b) {
                out.push(*b);
            }
        }
        if self.sampler.is_some() {
            out.push(ResourceBinding {
                set: RESOURCE_DESCRIPTOR_SET,
                binding: SAMPLER_BINDING,
                kind: ResourceKind::Sampler,
                dim: None,
            });
        }
        out.sort_by_key(|b| b.binding);
        out
    }

    pub(super) fn inline_samplers(&self) -> Vec<[u32; 4]> {
        self.inline_samplers.clone()
    }
}

/// SPIR-V image shape of an RDNA 2 `dim`: `(Dim, arrayed, multisampled)`.
/// Sampled `MimgDim::Cube` uses `DIM_CUBE` with `arrayed = 1` (`CubeArray` at binding 3);
/// non-sampled cube ops route to `MimgDim::D2Array` (bindings 5 / 13).
fn image_shape(dim: MimgDim, storage: bool) -> (u32, u32, u32) {
    match dim {
        MimgDim::D1 => (DIM_1D, 0, 0),
        MimgDim::D2 => (DIM_2D, 0, 0),
        MimgDim::D3 => (DIM_3D, 0, 0),
        MimgDim::Cube if !storage => (DIM_CUBE, 1, 0),
        MimgDim::Cube => (DIM_2D, 1, 0),
        MimgDim::D1Array => (DIM_1D, 1, 0),
        MimgDim::D2Array => (DIM_2D, 1, 0),
        MimgDim::D2Msaa => (DIM_2D, 0, 1),
        MimgDim::D2MsaaArray => (DIM_2D, 1, 1),
    }
}

/// Fixed bindless sampler slot (`0..=3`, matching `hamlet_vk::textures::FIXED_SAMPLERS`)
/// for an inline RDNA 2 hardware sampler descriptor (`SQ_IMG_SAMP_WORD0..3`):
/// `0` = linear/clamp, `1` = linear/wrap, `2` = point/clamp, `3` = point/wrap.
pub(super) fn inline_sampler_slot(words: [u32; 4]) -> u32 {
    // WORD2[21:20] = XY_MAG_FILTER, [23:22] = XY_MIN_FILTER (bit 0 = linear: 1 bilinear, 3 aniso-bilinear).
    let linear = ((words[2] >> 20) & 0x5) != 0;
    // WORD0[2:0] = CLAMP_X (0 = wrap, 1 = mirror; 2..=7 = clamp / border).
    let wrap = (words[0] & 0x7) <= 1;
    (if linear { 0 } else { 2 }) + u32::from(wrap)
}

impl SpvBuilder {
    /// `OpTypeVector` of `n` x `elem`, declared once.
    pub(super) fn vec_type(&mut self, elem: u32, n: u32) -> u32 {
        if self.res.vec_types.is_empty() {
            // Vectors declared up front by the module header.
            let known = [
                ((self.ty_f32, 2), self.ty_v2f32),
                ((self.ty_u32, 3), self.ty_v3u32),
                ((self.ty_f32, 3), self.ty_v3f32),
                ((self.ty_u32, 4), self.ty_v4u32),
            ];
            self.res.vec_types.extend(known);
        }
        if let Some(&id) = self.res.vec_types.get(&(elem, n)) {
            return id;
        }
        let id = self.id();
        self.types_consts.push(inst(OP_TYPE_VECTOR, &[id, elem, n]));
        self.res.vec_types.insert((elem, n), id);
        id
    }

    /// `OpTypePointer` to `pointee` in `storage_class`, declared once.
    pub(super) fn ptr_type(&mut self, storage_class: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.res.ptr_types.get(&(storage_class, pointee)) {
            return id;
        }
        let id = self.id();
        self.types_consts
            .push(inst(OP_TYPE_POINTER, &[id, storage_class, pointee]));
        self.res.ptr_types.insert((storage_class, pointee), id);
        id
    }

    // ------------------------------------------------------------------------------------
    // Buffer descriptors
    // ------------------------------------------------------------------------------------

    /// 48-bit guest base address of the buffer descriptor in `s[srsrc..srsrc + 4]`.
    pub(super) fn buffer_desc_base(&mut self, srsrc: u8) -> u32 {
        if self.fast_codegen
            && let Some(h) = self.loop_mubuf_bases.get(&srsrc).copied()
        {
            return h.raw_base;
        }
        let d0 = self.read_sgpr(srsrc);
        let d1 = self.read_sgpr(srsrc.wrapping_add(1));
        if self.ssa_active
            && self.fast_codegen
            && let Some(&base) = self.res.bb_buf_base.get(&(d0, d1))
        {
            return base;
        }
        let hi = self.u32_and_const(d1, 0xFFFF);
        let base = self.pack_u64(d0, hi);
        if self.ssa_active && self.fast_codegen {
            self.res.bb_buf_base.insert((d0, d1), base);
        }
        base
    }

    /// Decode `stride = (d1 >> 16) & 0x3FFF`, CSE'd in `bb_buf_fields` when `key` is `Some`
    /// (`ssa_active && fast_codegen`). Pure 0-label ALU.
    fn buf_stride(&mut self, key: Option<(u32, u32, u32, bool)>, d1: u32) -> u32 {
        if let Some(k) = key {
            debug_assert!(self.ssa_active && self.fast_codegen);
            if let Some(s) = self.res.bb_buf_fields.get(&k).and_then(|f| f.stride) {
                return s;
            }
        }
        let c16 = self.const_u32(16);
        let st_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d1, c16);
        let stride = self.u32_and_const(st_sh, 0x3FFF);
        if let Some(k) = key {
            self.res.bb_buf_fields.entry(k).or_default().stride = Some(stride);
        }
        stride
    }

    /// Compare `stride == 0`, CSE'd in `bb_buf_fields` when `key` is `Some`. Pure 0-label ALU.
    fn buf_no_stride(&mut self, key: Option<(u32, u32, u32, bool)>, stride: u32) -> u32 {
        if let Some(k) = key {
            debug_assert!(self.ssa_active && self.fast_codegen);
            if let Some(ns) = self.res.bb_buf_fields.get(&k).and_then(|f| f.no_stride) {
                return ns;
            }
        }
        let c0 = self.const_u32(0);
        let no_stride = self.op2(OP_I_EQUAL, self.ty_bool, stride, c0);
        if let Some(k) = key {
            self.res.bb_buf_fields.entry(k).or_default().no_stride = Some(no_stride);
        }
        no_stride
    }

    /// Decode `oob_sel = (d3 >> 28) & 3`, CSE'd in `bb_buf_fields` when `key` is `Some`. Pure 0-label ALU.
    fn buf_oob_sel(&mut self, key: Option<(u32, u32, u32, bool)>, d3: u32) -> u32 {
        if let Some(k) = key {
            debug_assert!(self.ssa_active && self.fast_codegen);
            if let Some(sel) = self.res.bb_buf_fields.get(&k).and_then(|f| f.oob_sel) {
                return sel;
            }
        }
        let c28 = self.const_u32(28);
        let sel_sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d3, c28);
        let sel = self.u32_and_const(sel_sh, 3);
        if let Some(k) = key {
            self.res.bb_buf_fields.entry(k).or_default().oob_sel = Some(sel);
        }
        sel
    }

    /// Compare `oob_sel == 2`, CSE'd in `bb_buf_fields` when `key` is `Some`. Pure 0-label ALU.
    fn buf_is2(&mut self, key: Option<(u32, u32, u32, bool)>, sel: u32) -> u32 {
        if let Some(k) = key {
            debug_assert!(self.ssa_active && self.fast_codegen);
            if let Some(is2) = self.res.bb_buf_fields.get(&k).and_then(|f| f.is2) {
                return is2;
            }
        }
        let c2 = self.const_u32(2);
        let is2 = self.op2(OP_I_EQUAL, self.ty_bool, sel, c2);
        if let Some(k) = key {
            self.res.bb_buf_fields.entry(k).or_default().is2 = Some(is2);
        }
        is2
    }

    /// Compare `(sel == 0, sel == 1, sel == 2)`, CSE'd in `bb_buf_fields` when `key` is `Some`.
    /// Pure 0-label ALU.
    fn buf_oob_cmps(&mut self, key: Option<(u32, u32, u32, bool)>, sel: u32) -> (u32, u32, u32) {
        let cached = key.and_then(|k| {
            debug_assert!(self.ssa_active && self.fast_codegen);
            self.res.bb_buf_fields.get(&k).copied()
        });
        let is0 = match cached.and_then(|f| f.is0) {
            Some(v) => v,
            None => {
                let c0 = self.const_u32(0);
                self.op2(OP_I_EQUAL, self.ty_bool, sel, c0)
            }
        };
        let is1 = match cached.and_then(|f| f.is1) {
            Some(v) => v,
            None => {
                let c1 = self.const_u32(1);
                self.op2(OP_I_EQUAL, self.ty_bool, sel, c1)
            }
        };
        let is2 = match cached.and_then(|f| f.is2) {
            Some(v) => v,
            None => {
                let c2 = self.const_u32(2);
                self.op2(OP_I_EQUAL, self.ty_bool, sel, c2)
            }
        };
        if let Some(k) = key {
            let e = self.res.bb_buf_fields.entry(k).or_default();
            e.is0 = Some(is0);
            e.is1 = Some(is1);
            e.is2 = Some(is2);
        }
        (is0, is1, is2)
    }

    /// Compare `num != 0`, CSE'd in `bb_buf_fields` when `key` is `Some`. Pure 0-label ALU.
    fn buf_num_nz(&mut self, key: Option<(u32, u32, u32, bool)>, num: u32) -> u32 {
        if let Some(k) = key {
            debug_assert!(self.ssa_active && self.fast_codegen);
            if let Some(nz) = self.res.bb_buf_fields.get(&k).and_then(|f| f.num_nz) {
                return nz;
            }
        }
        let c0 = self.const_u32(0);
        let num_nz = self.op2(OP_I_NOT_EQUAL, self.ty_bool, num, c0);
        if let Some(k) = key {
            self.res.bb_buf_fields.entry(k).or_default().num_nz = Some(num_nz);
        }
        num_nz
    }

    /// 64-bit byte offset relative to a `MUBUF` / `MTBUF` descriptor's base address:
    /// `soffset + offset + (offen ? v[offset] : 0) + (idxen ? v[index] * stride : 0)`.
    /// All terms are `u32` (with `stride <= 0x3FFF`), so the sum is `< 2^47` and cannot wrap `u64`.
    fn mubuf_rel_offset64(
        &mut self,
        stride: u32,
        soffset: Option<Operand>,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
    ) -> u32 {
        let mut rel: Option<u32> = if offset != 0 {
            Some(self.const_u64(offset as u64))
        } else {
            None
        };
        let add_u64 = |s: &mut Self, acc: Option<u32>, term: u32| -> Option<u32> {
            Some(match acc {
                None => term,
                Some(a) => s.op2(OP_I_ADD, s.ty_u64, a, term),
            })
        };
        match soffset {
            None | Some(Operand::InlineInt(0)) | Some(Operand::Null) => {}
            Some(o) => {
                let so = self.read_operand_u32(o);
                let so64 = self.zext64(so);
                rel = add_u64(self, rel, so64);
            }
        }
        if idxen {
            let idx = self.read_vgpr(vaddr);
            let idx64 = self.zext64(idx);
            let stride64 = self.zext64(stride);
            let scaled = self.op2(OP_I_MUL, self.ty_u64, idx64, stride64);
            rel = add_u64(self, rel, scaled);
        }
        if offen {
            let off = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
            let off64 = self.zext64(off);
            rel = add_u64(self, rel, off64);
        }
        rel.unwrap_or_else(|| self.const_u64(0))
    }

    /// Per-lane guest address of a `MUBUF` / `MTBUF` access:
    /// `base + soffset + offset + (offen ? v[offset] : 0) + (idxen ? v[index] * stride : 0)`.
    /// With both `idxen` and `offen` the index is `vaddr` and the offset `vaddr + 1`.
    pub(super) fn buffer_address(
        &mut self,
        srsrc: u8,
        soffset: Option<Operand>,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
    ) -> u32 {
        if self.fast_codegen
            && let Some(h) = self.loop_mubuf_bases.get(&srsrc).copied()
        {
            let zero_soff = matches!(
                soffset,
                None | Some(Operand::InlineInt(0)) | Some(Operand::Null)
            );
            if offset == 0 && zero_soff && !idxen && !offen {
                return h.raw_base;
            }
            let rel = self.mubuf_rel_offset64(h.stride, soffset, offset, offen, idxen, vaddr);
            return self.op2(OP_I_ADD, self.ty_u64, h.raw_base, rel);
        }
        let mut addr = self.buffer_desc_base(srsrc);
        if offset != 0 {
            let c = self.const_u64(offset as u64);
            addr = self.op2(OP_I_ADD, self.ty_u64, addr, c);
        }
        match soffset {
            None | Some(Operand::InlineInt(0)) | Some(Operand::Null) => {}
            Some(o) => {
                let so = self.read_operand_u32(o);
                let so64 = self.zext64(so);
                addr = self.op2(OP_I_ADD, self.ty_u64, addr, so64);
            }
        }
        if idxen {
            let d1 = self.read_sgpr(srsrc.wrapping_add(1));
            let stride = if self.ssa_active && self.fast_codegen {
                let d2 = self.read_sgpr(srsrc.wrapping_add(2));
                let d3 = match self.sgpr_consts.get(&srsrc.wrapping_add(3)).copied() {
                    Some(v) => self.const_u32(v),
                    None => self.read_sgpr(srsrc.wrapping_add(3)),
                };
                self.buf_stride(Some((d1, d2, d3, false)), d1)
            } else {
                let c16 = self.const_u32(16);
                let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d1, c16);
                self.u32_and_const(sh, 0x3FFF)
            };
            let idx = self.read_vgpr(vaddr);
            let idx64 = self.zext64(idx);
            let stride64 = self.zext64(stride);
            let scaled = self.op2(OP_I_MUL, self.ty_u64, idx64, stride64);
            addr = self.op2(OP_I_ADD, self.ty_u64, addr, scaled);
        }
        if offen {
            let off = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
            let off64 = self.zext64(off);
            addr = self.op2(OP_I_ADD, self.ty_u64, addr, off64);
        }
        addr
    }

    /// GFX10 buffer range check of a `MUBUF` / `MTBUF` access (public RDNA behaviour: an
    /// out-of-range load returns 0, an out-of-range store is dropped). `OOB_SELECT` =
    /// dword 3 `[29:28]`: 0 = structured with offset (index < num_records and, with a stride,
    /// offset < stride), 1 = structured (index < num_records), 2 = disabled, 3 = raw (offset <
    /// num_records). The offset is the instruction + VGPR offset (soffset excluded). Without
    /// `idxen` the index is 0. m6 p3a3: missing, out-of-range stores of the title's compute
    /// shaders landed in CPU data next to the buffer. `CompileOptions` has no switch; the
    /// frontend can disable it with `HAMLET_BUFFER_BOUNDS=0` (read here at compile time).
    pub(super) fn buffer_in_range(&mut self, srsrc: u8, offset: u16, offen: bool, idxen: bool, vaddr: u8) -> u32 {
        if std::env::var("HAMLET_BUFFER_BOUNDS").is_ok_and(|v| v == "0") {
            return self.const_true;
        }
        let cse_on = self.ssa_active && self.fast_codegen;
        if self.fast_codegen {
            let const_d3 = self.sgpr_consts.get(&srsrc.wrapping_add(3)).copied();
            if const_d3.is_some_and(|d3| ((d3 >> 28) & 3) == 2) {
                return self.const_true;
            }
            let hoisted = self.loop_mubuf_bases.get(&srsrc).copied();
            let num = match hoisted {
                Some(h) => h.num_records,
                None => self.read_sgpr(srsrc.wrapping_add(2)),
            };
            // When `!idxen && !offen && offset == 0`, index == 0 and off == 0:
            // `0 < stride || stride == 0` is always true, so modes 0, 1, and 3 all reduce to `num != 0`.
            if !idxen && !offen && offset == 0 {
                if let Some(d3_val) = const_d3 {
                    let key = cse_on.then(|| match hoisted {
                        Some(h) => (h.stride, h.num_records, h.oob_sel, true),
                        None => (
                            self.read_sgpr(srsrc.wrapping_add(1)),
                            num,
                            self.const_u32(d3_val),
                            false,
                        ),
                    });
                    return self.buf_num_nz(key, num);
                }
                let (key, d3_opt) = match hoisted {
                    Some(h) => (
                        cse_on.then_some((h.stride, h.num_records, h.oob_sel, true)),
                        None,
                    ),
                    None => {
                        let d3 = self.read_sgpr(srsrc.wrapping_add(3));
                        let key = cse_on.then(|| (self.read_sgpr(srsrc.wrapping_add(1)), num, d3, false));
                        (key, Some(d3))
                    }
                };
                if let Some(k) = key
                    && let Some(ok) = self.res.bb_buf_fields.get(&k).and_then(|f| f.zero_off_ok)
                {
                    return ok;
                }
                let sel = match (hoisted, d3_opt) {
                    (Some(h), _) => h.oob_sel,
                    (None, Some(d3)) => self.buf_oob_sel(key, d3),
                    (None, None) => unreachable!(),
                };
                let num_nz = self.buf_num_nz(key, num);
                let is2 = self.buf_is2(key, sel);
                let ok = self.op2(OP_LOGICAL_OR, self.ty_bool, is2, num_nz);
                if let Some(k) = key {
                    self.res.bb_buf_fields.entry(k).or_default().zero_off_ok = Some(ok);
                }
                return ok;
            }
            if let Some(d3_val) = const_d3 {
                let sel = (d3_val >> 28) & 3;
                match sel {
                    1 => {
                        return if idxen {
                            let index = self.read_vgpr(vaddr);
                            self.op2(OP_U_LESS_THAN, self.ty_bool, index, num)
                        } else {
                            let key = cse_on.then(|| match hoisted {
                                Some(h) => (h.stride, h.num_records, h.oob_sel, true),
                                None => (
                                    self.read_sgpr(srsrc.wrapping_add(1)),
                                    num,
                                    self.const_u32(d3_val),
                                    false,
                                ),
                            });
                            self.buf_num_nz(key, num)
                        };
                    }
                    3 => {
                        let mut off = self.const_u32(offset as u32);
                        if offen {
                            let v = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
                            off = self.op2(OP_I_ADD, self.ty_u32, off, v);
                        }
                        return self.op2(OP_U_LESS_THAN, self.ty_bool, off, num);
                    }
                    _ => {
                        let key = cse_on.then(|| match hoisted {
                            Some(h) => (h.stride, h.num_records, h.oob_sel, true),
                            None => (
                                self.read_sgpr(srsrc.wrapping_add(1)),
                                num,
                                self.const_u32(d3_val),
                                false,
                            ),
                        });
                        let idx_ok = if idxen {
                            let index = self.read_vgpr(vaddr);
                            self.op2(OP_U_LESS_THAN, self.ty_bool, index, num)
                        } else {
                            self.buf_num_nz(key, num)
                        };
                        if !offen && offset == 0 {
                            return idx_ok;
                        }
                        let stride = match hoisted {
                            Some(h) => h.stride,
                            None => {
                                let d1 = match key {
                                    Some((d1, _, _, _)) => d1,
                                    None => self.read_sgpr(srsrc.wrapping_add(1)),
                                };
                                self.buf_stride(key, d1)
                            }
                        };
                        let mut off = self.const_u32(offset as u32);
                        if offen {
                            let v = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
                            off = self.op2(OP_I_ADD, self.ty_u32, off, v);
                        }
                        let off_lt_stride = self.op2(OP_U_LESS_THAN, self.ty_bool, off, stride);
                        let no_stride = self.buf_no_stride(key, stride);
                        let off_ok = self.op2(OP_LOGICAL_OR, self.ty_bool, no_stride, off_lt_stride);
                        return self.op2(OP_LOGICAL_AND, self.ty_bool, idx_ok, off_ok);
                    }
                }
            }
            if let Some(h) = hoisted {
                // Loop-hoisted descriptor fields: skip re-reading `srsrc+1/+2/+3` and shifting.
                let key = cse_on.then_some((h.stride, h.num_records, h.oob_sel, true));
                let idx_ok = if idxen {
                    let index = self.read_vgpr(vaddr);
                    self.op2(OP_U_LESS_THAN, self.ty_bool, index, h.num_records)
                } else {
                    self.buf_num_nz(key, h.num_records)
                };
                let mut off = self.const_u32(offset as u32);
                if offen {
                    let v = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
                    off = self.op2(OP_I_ADD, self.ty_u32, off, v);
                }
                let s0_ok = if !offen && offset == 0 {
                    idx_ok
                } else {
                    let off_lt_stride = self.op2(OP_U_LESS_THAN, self.ty_bool, off, h.stride);
                    let no_stride = self.buf_no_stride(key, h.stride);
                    let off_ok = self.op2(OP_LOGICAL_OR, self.ty_bool, no_stride, off_lt_stride);
                    self.op2(OP_LOGICAL_AND, self.ty_bool, idx_ok, off_ok)
                };
                let raw_ok = if !offen && offset == 0 {
                    self.buf_num_nz(key, h.num_records)
                } else {
                    self.op2(OP_U_LESS_THAN, self.ty_bool, off, h.num_records)
                };
                let (is0, is1, is2) = self.buf_oob_cmps(key, h.oob_sel);
                let r23 = self.select(self.ty_bool, is2, self.const_true, raw_ok);
                let r123 = self.select(self.ty_bool, is1, idx_ok, r23);
                return self.select(self.ty_bool, is0, s0_ok, r123);
            }
        }
        let d1 = self.read_sgpr(srsrc.wrapping_add(1));
        let num = self.read_sgpr(srsrc.wrapping_add(2));
        let d3 = self.read_sgpr(srsrc.wrapping_add(3));
        let key = cse_on.then_some((d1, num, d3, false));
        let sel = self.buf_oob_sel(key, d3);
        let idx_ok = if idxen {
            let index = self.read_vgpr(vaddr);
            self.op2(OP_U_LESS_THAN, self.ty_bool, index, num)
        } else if self.fast_codegen {
            self.buf_num_nz(key, num)
        } else {
            let c0 = self.const_u32(0);
            self.op2(OP_U_LESS_THAN, self.ty_bool, c0, num)
        };
        let mut off = self.const_u32(offset as u32);
        if offen {
            let v = self.read_vgpr(vaddr.wrapping_add(u8::from(idxen)));
            off = self.op2(OP_I_ADD, self.ty_u32, off, v);
        }
        let s0_ok = if self.fast_codegen && !offen && offset == 0 {
            idx_ok
        } else {
            let stride = self.buf_stride(key, d1);
            let off_lt_stride = self.op2(OP_U_LESS_THAN, self.ty_bool, off, stride);
            let no_stride = self.buf_no_stride(key, stride);
            let off_ok = self.op2(OP_LOGICAL_OR, self.ty_bool, no_stride, off_lt_stride);
            self.op2(OP_LOGICAL_AND, self.ty_bool, idx_ok, off_ok)
        };
        let raw_ok = if self.fast_codegen && !offen && offset == 0 {
            self.buf_num_nz(key, num)
        } else {
            self.op2(OP_U_LESS_THAN, self.ty_bool, off, num)
        };
        let (is0, is1, is2) = self.buf_oob_cmps(key, sel);
        let r23 = self.select(self.ty_bool, is2, self.const_true, raw_ok);
        let r123 = self.select(self.ty_bool, is1, idx_ok, r23);
        self.select(self.ty_bool, is0, s0_ok, r123)
    }

    /// Store directly into a VGPR variable (caller is inside the lane-active branch).
    fn set_vgpr(&mut self, v: u8, val: u32) {
        if let Some(&var) = self.vgpr_vars.get(&v) {
            self.store_var(var, val);
            self.replicate_to_shadows(v, var);
        }
    }

    // ------------------------------------------------------------------------------------
    // Loop-preheader hoisted MUBUF / GLOBAL zero-PT-lookup helpers
    // ------------------------------------------------------------------------------------

    /// Overflow-safe unsigned span check for any `rel_off: u64` (including wrapped negative
    /// `GLOBAL` signed immediates) against `avail_bytes: u32` (`access_bytes >= 1`):
    /// `(rel_off < rel_off + access_bytes) && (rel_off + access_bytes <= zext64(avail_bytes))`.
    fn hoisted_fits_span(&mut self, rel_off: u32, avail_bytes: u32, access_bytes: u64) -> u32 {
        let avail64 = self.zext64(avail_bytes);
        let c_bytes = self.const_u64(access_bytes);
        let end_off = self.op2(OP_I_ADD, self.ty_u64, rel_off, c_bytes);
        let no_wrap = self.op2(OP_U_LESS_THAN, self.ty_bool, rel_off, end_off);
        let in_span = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, end_off, avail64);
        self.op2(OP_LOGICAL_AND, self.ty_bool, no_wrap, in_span)
    }

    /// Store-safety guard for a loop-hoisted base (which was translated with `page_entry_with_run`):
    /// verifies `raw_base` lies in a writable guest band (outside guard bands), `host_base`'s page
    /// is not the shared read-only zero page, and `[rel_off, rel_off + access_bytes)` stays inside
    /// `avail_bytes` (so `CONTIG_RUN` guarantees every touched page is mapped and writable).
    fn hoisted_fits_store(
        &mut self,
        raw_base: u32,
        host_base: u32,
        null_page: u32,
        avail_bytes: u32,
        rel_off: u32,
        access_bytes: u64,
    ) -> u32 {
        let lo32 = self.u64_lo(raw_base);
        let hi32 = self.u64_hi(raw_base);
        let c16 = self.const_u32(16);
        let lo_page = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, lo32, c16);
        let c0 = self.const_u32(0);
        let hi_is_zero = self.op2(OP_I_EQUAL, self.ty_bool, hi32, c0);
        let c_guard = self.const_u32(STORE_GUARD_PAGES);
        let c_low_span = self.const_u32(STORE_HIGH_GUARD_FIRST - STORE_GUARD_PAGES);
        let lo_adj = self.op2(OP_I_SUB, self.ty_u32, lo_page, c_guard);
        let lo_in_band = self.op2(OP_U_LESS_THAN, self.ty_bool, lo_adj, c_low_span);
        let in_low = self.op2(OP_LOGICAL_AND, self.ty_bool, hi_is_zero, lo_in_band);
        let c1 = self.const_u32(1);
        let c_hi_span = self.const_u32((GUEST_TABLE_PAGES >> 16) - 1);
        let hi_adj = self.op2(OP_I_SUB, self.ty_u32, hi32, c1);
        let in_high = self.op2(OP_U_LESS_THAN, self.ty_bool, hi_adj, c_hi_span);
        let in_band = self.op2(OP_LOGICAL_OR, self.ty_bool, in_low, in_high);

        // Recover exact `lo_page` (`host_base = lo_page + (raw_base & 0xFFFF)`) via subtraction
        // rather than `& !0xFFFF`, so unaligned `null_page` BDAs are still caught exactly.
        let off32 = self.u32_and_const(lo32, 0xFFFF);
        let off64 = self.zext64(off32);
        let host_page = self.op2(OP_I_SUB, self.ty_u64, host_base, off64);
        let not_null = self.op2(OP_I_NOT_EQUAL, self.ty_bool, host_page, null_page);
        let span_ok = self.hoisted_fits_span(rel_off, avail_bytes, access_bytes);
        let ok0 = self.op2(OP_LOGICAL_AND, self.ty_bool, in_band, not_null);
        self.op2(OP_LOGICAL_AND, self.ty_bool, ok0, span_ok)
    }

    /// Store `vals` directly to a proven-contiguous host BDA `base` using 128-bit `uvec4` stores
    /// plus scalar `u32` tail.
    pub(super) fn store_psb_dwords_direct(&mut self, base: u32, vals: &[u32]) {
        let mut k = 0usize;
        while k < vals.len() {
            let addr = if k == 0 {
                base
            } else {
                let c = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, base, c)
            };
            if vals.len() - k >= 4 {
                let vec = self.id();
                self.body.push(inst(
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v4u32, vec, vals[k], vals[k + 1], vals[k + 2], vals[k + 3]],
                ));
                let p = self.id();
                self.body
                    .push(inst(OP_CONVERT_U_TO_PTR, &[self.ty_ptr_psb_v4u32, p, addr]));
                self.body.push(inst(OP_STORE, &[p, vec, MEM_OP_ALIGNED, 4]));
                k += 4;
            } else {
                self.store_psb_u32(addr, vals[k]);
                k += 1;
            }
        }
    }

    /// Outlined inlineable (`FunctionControl = 0`) helper for loop-hoisted `n`-dword loads:
    /// `fn(pt_bda: u64, raw_base: u64, host_base: u64, avail_bytes: u32, rel_off: u64) -> ret_ty`.
    /// Emits 0 `OP_LABEL`s in `main` (preserving intra-BB SSA forwarding) and executes 0 page-table
    /// lookups on the fast path.
    fn get_or_create_hoisted_load_dwords_fn(&mut self, n: u32) -> (u32, u32) {
        if let Some(&entry) = self.res.hoisted_load_dword_fns.get(&n) {
            return entry;
        }
        let ret_ty = if n == 1 {
            self.ty_u32
        } else {
            let c_n = self.const_u32(n);
            let ty_arr = self.id();
            self.types_consts
                .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c_n]));
            ty_arr
        };
        let ty_fn = self.get_or_create_fn_type(
            ret_ty,
            &[self.ty_u64, self.ty_u64, self.ty_u64, self.ty_u32, self.ty_u64],
        );
        let fn_id = self.id();
        let (p_pt, p_raw, p_host, p_avail, p_rel) =
            (self.id(), self.id(), self.id(), self.id(), self.id());
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let fits = self.hoisted_fits_span(p_rel, p_avail, 4 * n as u64);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let host = self.op2(OP_I_ADD, self.ty_u64, p_host, p_rel);
        let fast = self.load_psb_dwords_direct_mode(host, n, false);
        let pred_fast = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let va = self.op2(OP_I_ADD, self.ty_u64, p_raw, p_rel);
        let slow = self.call_fallback_load_dwords(va, n, false);
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mut vals = Vec::with_capacity(n as usize);
        for (fv, sv) in fast.into_iter().zip(slow) {
            let r = self.id();
            self.body
                .push(inst(OP_PHI, &[self.ty_u32, r, fv, pred_fast, sv, pred_slow]));
            vals.push(r);
        }
        if n == 1 {
            self.body.push(inst(OP_RETURN_VALUE, &[vals[0]]));
        } else {
            let arr = self.id();
            let mut ops = vec![ret_ty, arr];
            ops.extend_from_slice(&vals);
            self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &ops));
            self.body.push(inst(OP_RETURN_VALUE, &[arr]));
        }

        let mut fn_insts = Vec::with_capacity(self.body.len() + 9);
        fn_insts.push(inst(OP_FUNCTION, &[ret_ty, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_raw]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_host]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_avail]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_rel]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.res.hoisted_load_dword_fns.insert(n, (fn_id, ret_ty));
        (fn_id, ret_ty)
    }

    fn call_hoisted_load_dwords(
        &mut self,
        raw_base: u32,
        host_base: u32,
        avail_bytes: u32,
        rel_off: u32,
        n: u32,
    ) -> Vec<u32> {
        let (fn_id, ret_ty) = self.get_or_create_hoisted_load_dwords_fn(n);
        let res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[
                ret_ty,
                res,
                fn_id,
                self.val_page_table_bda,
                raw_base,
                host_base,
                avail_bytes,
                rel_off,
            ],
        ));
        if n == 1 {
            return vec![res];
        }
        let mut out = Vec::with_capacity(n as usize);
        for k in 0..n {
            let e = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, res, k]));
            out.push(e);
        }
        out
    }

    /// Outlined helper for loop-hoisted 1-byte loads (0 `OP_LABEL`s in `main`, 0 PT lookups on hit).
    fn get_or_create_hoisted_load_u8_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.res.hoisted_load_u8_fn {
            return fn_id;
        }
        let ty_fn = self.get_or_create_fn_type(
            self.ty_u32,
            &[self.ty_u64, self.ty_u64, self.ty_u64, self.ty_u32, self.ty_u64],
        );
        let fn_id = self.id();
        let (p_pt, p_raw, p_host, p_avail, p_rel) =
            (self.id(), self.id(), self.id(), self.id(), self.id());
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let fits = self.hoisted_fits_span(p_rel, p_avail, 1);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let host = self.op2(OP_I_ADD, self.ty_u64, p_host, p_rel);
        let v_fast = self.load_psb_u8(host);
        let pred_fast = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let va = self.op2(OP_I_ADD, self.ty_u64, p_raw, p_rel);
        let host_slow = self.translate_guest_va(va);
        let v_slow = self.load_psb_u8(host_slow);
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let r = self.id();
        self.body.push(inst(
            OP_PHI,
            &[self.ty_u32, r, v_fast, pred_fast, v_slow, pred_slow],
        ));
        self.body.push(inst(OP_RETURN_VALUE, &[r]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 9);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_u32, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_raw]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_host]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_avail]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_rel]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.res.hoisted_load_u8_fn = Some(fn_id);
        fn_id
    }

    fn call_hoisted_load_u8(
        &mut self,
        raw_base: u32,
        host_base: u32,
        avail_bytes: u32,
        rel_off: u32,
        signed: bool,
    ) -> u32 {
        let fn_id = self.get_or_create_hoisted_load_u8_fn();
        let mut val = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[
                self.ty_u32,
                val,
                fn_id,
                self.val_page_table_bda,
                raw_base,
                host_base,
                avail_bytes,
                rel_off,
            ],
        ));
        if signed {
            let c24 = self.const_u32(24);
            let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, val, c24);
            val = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c24);
        }
        val
    }

    /// Outlined helper for loop-hoisted 2-byte loads (0 PT lookups on hit, even or odd alignment).
    fn get_or_create_hoisted_load_u16_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.res.hoisted_load_u16_fn {
            return fn_id;
        }
        let ty_fn = self.get_or_create_fn_type(
            self.ty_u32,
            &[self.ty_u64, self.ty_u64, self.ty_u64, self.ty_u32, self.ty_u64],
        );
        let fn_id = self.id();
        let (p_pt, p_raw, p_host, p_avail, p_rel) =
            (self.id(), self.id(), self.id(), self.id(), self.id());
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let fits = self.hoisted_fits_span(p_rel, p_avail, 2);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let host = self.op2(OP_I_ADD, self.ty_u64, p_host, p_rel);
        let lo32 = self.u64_lo(host);
        let odd = self.u32_and_const(lo32, 1);
        let c0 = self.const_u32(0);
        let even = self.op2(OP_I_EQUAL, self.ty_bool, odd, c0);
        let (lbl_ev, lbl_od, lbl_fm) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_fm, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[even, lbl_ev, lbl_od]));
        self.body.push(inst(OP_LABEL, &[lbl_ev]));
        let v_ev = self.load_psb_u16(host);
        self.body.push(inst(OP_BRANCH, &[lbl_fm]));
        self.body.push(inst(OP_LABEL, &[lbl_od]));
        let b0 = self.load_psb_u8(host);
        let c1_64 = self.const_u64(1);
        let host1 = self.op2(OP_I_ADD, self.ty_u64, host, c1_64);
        let b1 = self.load_psb_u8(host1);
        let c8 = self.const_u32(8);
        let hi_sh = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, b1, c8);
        let v_od = self.op2(OP_BITWISE_OR, self.ty_u32, b0, hi_sh);
        self.body.push(inst(OP_BRANCH, &[lbl_fm]));
        self.body.push(inst(OP_LABEL, &[lbl_fm]));
        let v_fast = self.id();
        self.body
            .push(inst(OP_PHI, &[self.ty_u32, v_fast, v_ev, lbl_ev, v_od, lbl_od]));
        let pred_fast = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let va = self.op2(OP_I_ADD, self.ty_u64, p_raw, p_rel);
        let v_slow = self.load_sub_dword(va, 2, false);
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let r = self.id();
        self.body.push(inst(
            OP_PHI,
            &[self.ty_u32, r, v_fast, pred_fast, v_slow, pred_slow],
        ));
        self.body.push(inst(OP_RETURN_VALUE, &[r]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 9);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_u32, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_raw]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_host]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_avail]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_rel]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.res.hoisted_load_u16_fn = Some(fn_id);
        fn_id
    }

    fn call_hoisted_load_u16(
        &mut self,
        raw_base: u32,
        host_base: u32,
        avail_bytes: u32,
        rel_off: u32,
        signed: bool,
    ) -> u32 {
        let fn_id = self.get_or_create_hoisted_load_u16_fn();
        let mut val = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[
                self.ty_u32,
                val,
                fn_id,
                self.val_page_table_bda,
                raw_base,
                host_base,
                avail_bytes,
                rel_off,
            ],
        ));
        if signed {
            let c16 = self.const_u32(16);
            let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, val, c16);
            val = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c16);
        }
        val
    }

    /// Outlined helper for loop-hoisted `n`-dword stores (non-diagnostic mode with hoisted
    /// `null`/`sink` BDAs): 0 PT lookups on mapped writable hit, full `store_guest_dwords` on miss.
    fn get_or_create_hoisted_store_dwords_fn(&mut self, n: u32) -> u32 {
        if let Some(&fn_id) = self.res.hoisted_store_dword_fns.get(&n) {
            return fn_id;
        }
        let mut params = vec![
            self.ty_u64,
            self.ty_u64,
            self.ty_u64,
            self.ty_u64,
            self.ty_u64,
            self.ty_u32,
            self.ty_u64,
        ];
        for _ in 0..n {
            params.push(self.ty_u32);
        }
        let ty_fn = self.get_or_create_fn_type(self.ty_void, &params);
        let fn_id = self.id();
        let (p_pt, p_null, p_sink, p_raw, p_host, p_avail, p_rel) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        let p_vals: Vec<u32> = (0..n).map(|_| self.id()).collect();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        let saved_null = self.val_null_page_bda;
        let saved_sink = self.val_sink_page_bda;
        self.val_page_table_bda = p_pt;
        self.val_null_page_bda = p_null;
        self.val_sink_page_bda = p_sink;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let fits = self.hoisted_fits_store(p_raw, p_host, p_null, p_avail, p_rel, 4 * n as u64);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let host = self.op2(OP_I_ADD, self.ty_u64, p_host, p_rel);
        self.store_psb_dwords_direct(host, &p_vals);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let va = self.op2(OP_I_ADD, self.ty_u64, p_raw, p_rel);
        self.store_guest_dwords(va, &p_vals);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        self.body.push(inst(OP_RETURN, &[]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 11 + n as usize);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_void, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_null]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_sink]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_raw]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_host]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_avail]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_rel]));
        for &pv in &p_vals {
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, pv]));
        }
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.val_null_page_bda = saved_null;
        self.val_sink_page_bda = saved_sink;
        self.resume_ssa_for_helper(saved_ssa);

        self.res.hoisted_store_dword_fns.insert(n, fn_id);
        fn_id
    }

    fn call_hoisted_store_dwords(
        &mut self,
        raw_base: u32,
        host_base: u32,
        avail_bytes: u32,
        rel_off: u32,
        vals: &[u32],
    ) {
        let fn_id = self.get_or_create_hoisted_store_dwords_fn(vals.len() as u32);
        let call_res = self.id();
        let mut ops = vec![
            self.ty_void,
            call_res,
            fn_id,
            self.val_page_table_bda,
            self.val_null_page_bda,
            self.val_sink_page_bda,
            raw_base,
            host_base,
            avail_bytes,
            rel_off,
        ];
        ops.extend_from_slice(vals);
        self.body.push(inst(OP_FUNCTION_CALL, &ops));
    }

    /// Outlined helper for loop-hoisted 1-byte or 2-byte stores (non-diagnostic mode).
    fn get_or_create_hoisted_store_sub_fn(&mut self, bytes: u8) -> u32 {
        debug_assert!(bytes == 1 || bytes == 2);
        if let Some(&fn_id) = self.res.hoisted_store_sub_fns.get(&bytes) {
            return fn_id;
        }
        let ty_fn = self.get_or_create_fn_type(
            self.ty_void,
            &[
                self.ty_u64,
                self.ty_u64,
                self.ty_u64,
                self.ty_u64,
                self.ty_u64,
                self.ty_u32,
                self.ty_u64,
                self.ty_u32,
            ],
        );
        let fn_id = self.id();
        let (p_pt, p_null, p_sink, p_raw, p_host, p_avail, p_rel, p_val) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        let saved_null = self.val_null_page_bda;
        let saved_sink = self.val_sink_page_bda;
        self.val_page_table_bda = p_pt;
        self.val_null_page_bda = p_null;
        self.val_sink_page_bda = p_sink;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let fits = self.hoisted_fits_store(p_raw, p_host, p_null, p_avail, p_rel, bytes as u64);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let host = self.op2(OP_I_ADD, self.ty_u64, p_host, p_rel);
        if bytes == 1 {
            self.store_psb_u8(host, p_val);
        } else {
            let lo32 = self.u64_lo(host);
            let odd = self.u32_and_const(lo32, 1);
            let c0 = self.const_u32(0);
            let even = self.op2(OP_I_EQUAL, self.ty_bool, odd, c0);
            let (lbl_ev, lbl_od, lbl_fm) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_fm, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[even, lbl_ev, lbl_od]));
            self.body.push(inst(OP_LABEL, &[lbl_ev]));
            self.store_psb_u16(host, p_val);
            self.body.push(inst(OP_BRANCH, &[lbl_fm]));
            self.body.push(inst(OP_LABEL, &[lbl_od]));
            self.store_psb_u8(host, p_val);
            let c1_64 = self.const_u64(1);
            let host1 = self.op2(OP_I_ADD, self.ty_u64, host, c1_64);
            let c8 = self.const_u32(8);
            let hi_byte = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, p_val, c8);
            self.store_psb_u8(host1, hi_byte);
            self.body.push(inst(OP_BRANCH, &[lbl_fm]));
            self.body.push(inst(OP_LABEL, &[lbl_fm]));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let va = self.op2(OP_I_ADD, self.ty_u64, p_raw, p_rel);
        self.store_sub_dword(va, bytes, p_val);
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        self.body.push(inst(OP_RETURN, &[]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 12);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_void, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_null]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_sink]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_raw]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_host]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_avail]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_rel]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_val]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.val_null_page_bda = saved_null;
        self.val_sink_page_bda = saved_sink;
        self.resume_ssa_for_helper(saved_ssa);

        self.res.hoisted_store_sub_fns.insert(bytes, fn_id);
        fn_id
    }

    fn call_hoisted_store_sub(
        &mut self,
        raw_base: u32,
        host_base: u32,
        avail_bytes: u32,
        rel_off: u32,
        bytes: u8,
        val: u32,
    ) {
        let fn_id = self.get_or_create_hoisted_store_sub_fn(bytes);
        let call_res = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[
                self.ty_void,
                call_res,
                fn_id,
                self.val_page_table_bda,
                self.val_null_page_bda,
                self.val_sink_page_bda,
                raw_base,
                host_base,
                avail_bytes,
                rel_off,
                val,
            ],
        ));
    }

    /// `Inst::Global` loads and stores, consuming loop-preheader hoisted `self.loop_global_bases`
    /// when `saddr` is hoisted for 0-PT-lookup fast paths while keeping intra-BB SSA intact.
    pub(super) fn emit_global(
        &mut self,
        op: GlobalMemOp,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        saddr: Option<u8>,
        offset: i16,
    ) {
        let lbl_merge = if self.exec_always_active {
            0
        } else {
            let active = self.emit_lane_active();
            let lbl_do = self.id();
            let lbl_merge = self.id();
            self.res.clear_bb_cse();
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_do]));
            lbl_merge
        };

        let hoisted = if self.fast_codegen
            && self.opts.use_page_table
            && !crate::legacy_bda()
            && let Some(s) = saddr
            && s < 105
        {
            self.loop_global_bases.get(&s).copied()
        } else {
            None
        };

        if let Some(h) = hoisted {
            let v_off32 = self.read_vgpr(vaddr);
            let v_off64 = self.zext64(v_off32);
            let rel_off = if offset != 0 {
                let c_off = self.const_u64(offset as i64 as u64);
                self.op2(OP_I_ADD, self.ty_u64, v_off64, c_off)
            } else {
                v_off64
            };
            let can_hoist_store = !self.emit_diag
                && self.val_null_page_bda != 0
                && self.val_sink_page_bda != 0;
            if let Some(bytes) = op.sub_dword_bytes() {
                if op.is_load() {
                    let signed = matches!(op, GlobalMemOp::LoadSbyte | GlobalMemOp::LoadSshort);
                    let val = match bytes {
                        1 => self.call_hoisted_load_u8(h.raw_base, h.host_base, h.avail_bytes, rel_off, signed),
                        2 => self.call_hoisted_load_u16(h.raw_base, h.host_base, h.avail_bytes, rel_off, signed),
                        _ => {
                            let va = self.op2(OP_I_ADD, self.ty_u64, h.raw_base, rel_off);
                            self.load_sub_dword(va, bytes, signed)
                        }
                    };
                    self.set_vgpr(vdst, val);
                } else {
                    let val = self.read_vgpr(vdata);
                    if can_hoist_store && matches!(bytes, 1 | 2) {
                        self.call_hoisted_store_sub(h.raw_base, h.host_base, h.avail_bytes, rel_off, bytes, val);
                    } else {
                        let va = self.op2(OP_I_ADD, self.ty_u64, h.raw_base, rel_off);
                        self.store_sub_dword(va, bytes, val);
                    }
                }
            } else if op.is_load() {
                let vals = self.call_hoisted_load_dwords(
                    h.raw_base,
                    h.host_base,
                    h.avail_bytes,
                    rel_off,
                    op.data_dwords() as u32,
                );
                for (k, val) in vals.into_iter().enumerate() {
                    self.set_vgpr(vdst.wrapping_add(k as u8), val);
                }
            } else {
                let vals: Vec<u32> = (0..op.data_dwords())
                    .map(|k| self.read_vgpr(vdata.wrapping_add(k)))
                    .collect();
                if can_hoist_store {
                    self.call_hoisted_store_dwords(h.raw_base, h.host_base, h.avail_bytes, rel_off, &vals);
                } else {
                    let va = self.op2(OP_I_ADD, self.ty_u64, h.raw_base, rel_off);
                    self.store_guest_dwords(va, &vals);
                }
            }
            if lbl_merge != 0 {
                self.res.clear_bb_cse();
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_merge]));
            }
            return;
        }

        let base_va = if let Some(s) = saddr {
            let s_lo = self.read_sgpr(s);
            let s_hi = self.read_sgpr(s.wrapping_add(1));
            let s_base = self.pack_u64(s_lo, s_hi);
            let v_off32 = self.read_vgpr(vaddr);
            let v_off64 = self.zext64(v_off32);
            self.op2(OP_I_ADD, self.ty_u64, s_base, v_off64)
        } else {
            let lo = self.read_vgpr(vaddr);
            let hi = self.read_vgpr(vaddr.wrapping_add(1));
            self.pack_u64(lo, hi)
        };
        let va_with_off = if offset != 0 {
            let c_off = self.const_u64(offset as i64 as u64);
            self.op2(OP_I_ADD, self.ty_u64, base_va, c_off)
        } else {
            base_va
        };

        if let Some(bytes) = op.sub_dword_bytes() {
            if op.is_load() {
                let signed = matches!(op, GlobalMemOp::LoadSbyte | GlobalMemOp::LoadSshort);
                let val = self.load_sub_dword(va_with_off, bytes, signed);
                self.set_vgpr(vdst, val);
            } else {
                let val = self.read_vgpr(vdata);
                self.store_sub_dword(va_with_off, bytes, val);
            }
        } else if op.is_load() {
            let vals = self.load_guest_dwords(va_with_off, op.data_dwords() as u32);
            for (k, val) in vals.into_iter().enumerate() {
                self.set_vgpr(vdst.wrapping_add(k as u8), val);
            }
        } else {
            let vals: Vec<u32> = (0..op.data_dwords())
                .map(|k| self.read_vgpr(vdata.wrapping_add(k)))
                .collect();
            self.store_guest_dwords(va_with_off, &vals);
        }

        if lbl_merge != 0 {
            self.res.clear_bb_cse();
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
        }
    }

    /// True when a `MUBUF` instruction is a standalone raw 1-dword or 1-byte load eligible for
    /// 0-label fault-free lowering (`use_page_table` maps guest VA 0 to the 64 KiB zero page, so
    /// selecting `safe_addr = go ? addr : 0` + `OpSelect(in_range, val, 0)` is 100% fault-free
    /// and branchless, keeping intra-BB SSA active across it).
    #[inline]
    pub(super) fn is_branchless_mubuf_load(&self, op: MubufOp, tfe: bool) -> bool {
        self.fast_codegen
            && self.opts.use_page_table
            && !crate::legacy_bda()
            && !tfe
            && op.is_load()
            && !op.is_format()
            && ((op.sub_dword().is_none() && op.data_dwords() == 1)
                || matches!(op.sub_dword(), Some((1, _))))
    }

    /// `MUBUF` / `MTBUF` loads and stores for the active lane.
    pub(super) fn emit_buffer_op(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
    ) -> Result<(), EmitError> {
        // Reject what has no lowering before opening the lane-active branch.
        match *inst_ref {
            Inst::Mubuf { tfe, .. } => {
                if tfe {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
            }

            Inst::Mtbuf {
                op, format, tfe, ..
            } => {
                if tfe || !op.is_load() || op.is_d16() || BufFormat::from_gfx10(format).is_none() {
                    return Err(unimplemented(pc_bytes, inst_ref));
                }
            }
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        }

        // Fault-free fast path for raw `Mubuf` dword/byte loads when `use_page_table` is enabled:
        // OOB/inactive lanes translate VA 0 (aligned in the 64 KiB zero page) and `OpSelect`
        // yields 0 on OOB while `write_vgpr_masked` preserves inactive lanes.
        // - 1-dword (`LoadDword`) and 1-byte (`LoadUbyte`/`LoadSbyte`): 0 labels total!
        // - 2/3/4-dword (`LoadDwordx2/x3/x4`, inside `exec_always_active`): skips the outer
        //   3-label `if (in_range)` diamond, leaving only the inner page-straddle check.
        if let Inst::Mubuf { op, vdata, vaddr, srsrc, soffset, offset, offen, idxen, tfe, .. } = *inst_ref
            && self.fast_codegen
            && self.opts.use_page_table
            && !crate::legacy_bda()
            && !tfe
            && op.is_load()
            && !op.is_format()
            && (self.is_branchless_mubuf_load(op, tfe)
                || (self.exec_always_active && op.sub_dword().is_none()))
        {
            let in_range = self.buffer_in_range(srsrc, offset, offen, idxen, vaddr);
            let go = if self.exec_always_active {
                in_range
            } else {
                let active = self.emit_lane_active();
                self.op2(OP_LOGICAL_AND, self.ty_bool, active, in_range)
            };
            if let Some(hoisted) = self.loop_mubuf_bases.get(&srsrc).copied() {
                let rel_off =
                    self.mubuf_rel_offset64(hoisted.stride, soffset, offset, offen, idxen, vaddr);
                let (safe_raw_base, safe_rel) = if go == self.const_true {
                    (hoisted.raw_base, rel_off)
                } else {
                    let c0_64 = self.const_u64(0);
                    (
                        self.select(self.ty_u64, go, hoisted.raw_base, c0_64),
                        self.select(self.ty_u64, go, rel_off, c0_64),
                    )
                };
                if let Some((1, signed)) = op.sub_dword() {
                    let raw = self.call_hoisted_load_u8(
                        safe_raw_base,
                        hoisted.host_base,
                        hoisted.avail_bytes,
                        safe_rel,
                        signed,
                    );
                    let val = if in_range == self.const_true {
                        raw
                    } else {
                        let c0 = self.const_u32(0);
                        self.select(self.ty_u32, in_range, raw, c0)
                    };
                    self.write_vgpr_masked(vdata, val);
                } else {
                    let n = op.data_dwords() as u32;
                    let vals = self.call_hoisted_load_dwords(
                        safe_raw_base,
                        hoisted.host_base,
                        hoisted.avail_bytes,
                        safe_rel,
                        n,
                    );
                    let c0 = self.const_u32(0);
                    for (k, raw) in vals.into_iter().enumerate() {
                        let val = if in_range == self.const_true {
                            raw
                        } else {
                            self.select(self.ty_u32, in_range, raw, c0)
                        };
                        self.write_vgpr_masked(vdata.wrapping_add(k as u8), val);
                    }
                }
                return Ok(());
            }
            let addr = self.buffer_address(srsrc, soffset, offset, offen, idxen, vaddr);
            let safe_addr = if go == self.const_true {
                addr
            } else {
                let c0_64 = self.const_u64(0);
                self.select(self.ty_u64, go, addr, c0_64)
            };
            if let Some((1, signed)) = op.sub_dword() {
                let raw = self.load_sub_dword(safe_addr, 1, signed);
                let val = if in_range == self.const_true {
                    raw
                } else {
                    let c0 = self.const_u32(0);
                    self.select(self.ty_u32, in_range, raw, c0)
                };
                self.write_vgpr_masked(vdata, val);
            } else {
                let n = op.data_dwords() as u32;
                let vals = self.load_guest_dwords(safe_addr, n);
                let c0 = self.const_u32(0);
                for (k, raw) in vals.into_iter().enumerate() {
                    let val = if in_range == self.const_true {
                        raw
                    } else {
                        self.select(self.ty_u32, in_range, raw, c0)
                    };
                    self.write_vgpr_masked(vdata.wrapping_add(k as u8), val);
                }
            }
            return Ok(());
        }

        let active = self.emit_lane_active();
        let (b_srsrc, b_offset, b_offen, b_idxen, b_vaddr, b_vdata, zero_on_oob, is_store) = match *inst_ref {
            Inst::Mubuf { op, vdata, vaddr, srsrc, offset, offen, idxen, .. } => {
                (srsrc, offset, offen, idxen, vaddr, vdata, op.is_load().then(|| op.data_dwords()), !op.is_load())
            }
            Inst::Mtbuf { op, vdata, vaddr, srsrc, offset, offen, idxen, .. } => {
                (srsrc, offset, offen, idxen, vaddr, vdata, Some(op.components()), false)
            }
            _ => unreachable!("filtered above"),
        };
        let in_range = self.buffer_in_range(b_srsrc, b_offset, b_offen, b_idxen, b_vaddr);
        if is_store && self.emit_diag {
            let out = self.op1(OP_LOGICAL_NOT, self.ty_bool, in_range);
            let oob_active = self.op2(OP_LOGICAL_AND, self.ty_bool, active, out);
            let base = self.buffer_desc_base(b_srsrc);
            self.report_stray_store(oob_active, base, DIAG_OOB_STORE_COUNT);
        }
        let go = if self.exec_always_active {
            in_range
        } else {
            self.op2(OP_LOGICAL_AND, self.ty_bool, active, in_range)
        };
        let skip_branch = self.fast_codegen && self.exec_always_active && in_range == self.const_true;
        let lbl_merge = if skip_branch {
            0
        } else {
            self.res.clear_bb_cse();
            let lbl_do = self.id();
            let lbl_merge = self.id();
            if let Some(n) = zero_on_oob {
                if self.fast_codegen {
                    let lbl_else = self.id();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_else]));
                    self.body.push(inst(OP_LABEL, &[lbl_else]));
                    if self.exec_always_active {
                        let c0 = self.const_u32(0);
                        for k in 0..n {
                            self.set_vgpr(b_vdata.wrapping_add(k), c0);
                        }
                    } else {
                        let lbl_z = self.id();
                        let lbl_zm = self.id();
                        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_zm, 0]));
                        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_z, lbl_zm]));
                        self.body.push(inst(OP_LABEL, &[lbl_z]));
                        let c0 = self.const_u32(0);
                        for k in 0..n {
                            self.set_vgpr(b_vdata.wrapping_add(k), c0);
                        }
                        self.body.push(inst(OP_BRANCH, &[lbl_zm]));
                        self.body.push(inst(OP_LABEL, &[lbl_zm]));
                    }
                    self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_do]));
                } else {
                    let out = self.op1(OP_LOGICAL_NOT, self.ty_bool, in_range);
                    let oob_active = self.op2(OP_LOGICAL_AND, self.ty_bool, active, out);
                    let lbl_z = self.id();
                    let lbl_zm = self.id();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_zm, 0]));
                    self.body.push(inst(OP_BRANCH_CONDITIONAL, &[oob_active, lbl_z, lbl_zm]));
                    self.body.push(inst(OP_LABEL, &[lbl_z]));
                    let c0 = self.const_u32(0);
                    for k in 0..n {
                        self.set_vgpr(b_vdata.wrapping_add(k), c0);
                    }
                    self.body.push(inst(OP_BRANCH, &[lbl_zm]));
                    self.body.push(inst(OP_LABEL, &[lbl_zm]));
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                    self.body
                        .push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_do]));
                }
            } else {
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_do]));
            }
            lbl_merge
        };

        match *inst_ref {
            Inst::Mubuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                if self.fast_codegen
                    && self.opts.use_page_table
                    && !crate::legacy_bda()
                    && !op.is_format()
                    && let Some(hoisted) = self.loop_mubuf_bases.get(&srsrc).copied()
                {
                    let rel_off = self.mubuf_rel_offset64(
                        hoisted.stride,
                        soffset,
                        offset,
                        offen,
                        idxen,
                        vaddr,
                    );
                    let can_hoist_store = !self.emit_diag
                        && self.val_null_page_bda != 0
                        && self.val_sink_page_bda != 0;
                    if let Some((bytes, signed)) = op.sub_dword() {
                        if op.is_load() {
                            let val = match bytes {
                                1 => self.call_hoisted_load_u8(
                                    hoisted.raw_base,
                                    hoisted.host_base,
                                    hoisted.avail_bytes,
                                    rel_off,
                                    signed,
                                ),
                                2 => self.call_hoisted_load_u16(
                                    hoisted.raw_base,
                                    hoisted.host_base,
                                    hoisted.avail_bytes,
                                    rel_off,
                                    signed,
                                ),
                                _ => {
                                    let addr = self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, rel_off);
                                    self.load_sub_dword(addr, bytes, signed)
                                }
                            };
                            self.set_vgpr(vdata, val);
                        } else if can_hoist_store && matches!(bytes, 1 | 2) {
                            let val = self.read_vgpr(vdata);
                            self.call_hoisted_store_sub(
                                hoisted.raw_base,
                                hoisted.host_base,
                                hoisted.avail_bytes,
                                rel_off,
                                bytes,
                                val,
                            );
                        } else {
                            let addr = self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, rel_off);
                            let val = self.read_vgpr(vdata);
                            self.store_sub_dword(addr, bytes, val);
                        }
                    } else if op.is_load() {
                        let vals = self.call_hoisted_load_dwords(
                            hoisted.raw_base,
                            hoisted.host_base,
                            hoisted.avail_bytes,
                            rel_off,
                            op.data_dwords() as u32,
                        );
                        for (k, val) in vals.into_iter().enumerate() {
                            self.set_vgpr(vdata.wrapping_add(k as u8), val);
                        }
                    } else {
                        let vals: Vec<u32> = (0..op.data_dwords())
                            .map(|k| self.read_vgpr(vdata.wrapping_add(k)))
                            .collect();
                        if can_hoist_store {
                            self.call_hoisted_store_dwords(
                                hoisted.raw_base,
                                hoisted.host_base,
                                hoisted.avail_bytes,
                                rel_off,
                                &vals,
                            );
                        } else {
                            let addr = self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, rel_off);
                            self.store_guest_dwords(addr, &vals);
                        }
                    }
                } else {
                    let addr = self.buffer_address(srsrc, soffset, offset, offen, idxen, vaddr);
                    self.emit_mubuf_access(op, vdata, srsrc, addr);
                }
            }
            Inst::Mtbuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                format,
                offen,
                idxen,
                ..
            } => {
                let addr = self.buffer_address(srsrc, soffset, offset, offen, idxen, vaddr);
                let fmt = BufFormat::from_gfx10(format).expect("checked above");
                self.emit_mtbuf_load(op, vdata, addr, fmt);
            }
            _ => unreachable!("filtered above"),
        }

        if lbl_merge != 0 {
            self.res.clear_bb_cse();
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
        }
        Ok(())
    }

    /// Emit a burst of `>= 2` consecutive raw/structured `MUBUF` dword loads sharing identical
    /// `(srsrc, soffset, offen, idxen, vaddr)` under ONE `buffer_address` + ONE `page_entry_with_run`
    /// + ONE `avail_bytes >= span` check. Each load still enforces its own `buffer_in_range` check.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_mubuf_load_cluster(
        &mut self,
        srsrc: u8,
        soffset: Option<Operand>,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        loads: &[(MubufOp, u8, u16)],
    ) {
        debug_assert!(loads.len() >= 2);
        let min_off = loads.iter().map(|&(_, _, off)| off).min().unwrap();
        let max_end = loads
            .iter()
            .map(|&(op, _, off)| (off as u32) + 4 * (op.data_dwords() as u32))
            .max()
            .unwrap();
        let span = max_end - min_off as u32;

        let active = self.emit_lane_active();
        let mut in_ranges = Vec::with_capacity(loads.len());
        let mut any_in_range = self.const_false;
        let mut all_const_true = true;
        for &(_, _, off) in loads {
            let ir = self.buffer_in_range(srsrc, off, offen, idxen, vaddr);
            if ir != self.const_true {
                all_const_true = false;
            }
            any_in_range = if any_in_range == self.const_false {
                ir
            } else if any_in_range == self.const_true || ir == self.const_true {
                self.const_true
            } else {
                self.op2(OP_LOGICAL_OR, self.ty_bool, any_in_range, ir)
            };
            in_ranges.push(ir);
        }

        let fault_free = self.fast_codegen && self.opts.use_page_table;
        let go = if self.exec_always_active {
            any_in_range
        } else {
            self.op2(OP_LOGICAL_AND, self.ty_bool, active, any_in_range)
        };
        let skip_outer =
            self.exec_always_active && (any_in_range == self.const_true || fault_free);
        let lbl_outer_merge = if skip_outer {
            0
        } else {
            self.res.clear_bb_cse();
            let lbl_do = self.id();
            let lbl_else = self.id();
            let lbl_merge = self.id();
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_else]));
            self.body.push(inst(OP_LABEL, &[lbl_else]));
            if self.exec_always_active {
                let c0 = self.const_u32(0);
                for &(op, vdata, _) in loads {
                    for k in 0..op.data_dwords() {
                        self.set_vgpr(vdata.wrapping_add(k), c0);
                    }
                }
            } else {
                let lbl_z = self.id();
                let lbl_zm = self.id();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_zm, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_z, lbl_zm]));
                self.body.push(inst(OP_LABEL, &[lbl_z]));
                let c0 = self.const_u32(0);
                for &(op, vdata, _) in loads {
                    for k in 0..op.data_dwords() {
                        self.set_vgpr(vdata.wrapping_add(k), c0);
                    }
                }
                self.body.push(inst(OP_BRANCH, &[lbl_zm]));
                self.body.push(inst(OP_LABEL, &[lbl_zm]));
            }
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_do]));
            lbl_merge
        };

        let hoisted_opt = if self.fast_codegen && self.opts.use_page_table && !crate::legacy_bda() {
            self.loop_mubuf_bases.get(&srsrc).copied()
        } else {
            None
        };
        let (anchor_va, fits, fast_host_src) = if let Some(hoisted) = hoisted_opt {
            let rel_off =
                self.mubuf_rel_offset64(hoisted.stride, soffset, min_off, offen, idxen, vaddr);
            let raw_anchor_va = self.op2(OP_I_ADD, self.ty_u64, hoisted.raw_base, rel_off);
            let (anchor_va, safe_rel) = if skip_outer && !all_const_true && fault_free {
                let c0_64 = self.const_u64(0);
                (
                    self.select(self.ty_u64, any_in_range, raw_anchor_va, c0_64),
                    self.select(self.ty_u64, any_in_range, rel_off, c0_64),
                )
            } else {
                (raw_anchor_va, rel_off)
            };
            let fits = self.hoisted_fits_span(safe_rel, hoisted.avail_bytes, span as u64);
            (anchor_va, fits, (hoisted.host_base, safe_rel, true))
        } else {
            let raw_anchor_va = self.buffer_address(srsrc, soffset, min_off, offen, idxen, vaddr);
            let anchor_va = if skip_outer && !all_const_true && fault_free {
                let c0_64 = self.const_u64(0);
                self.select(self.ty_u64, any_in_range, raw_anchor_va, c0_64)
            } else {
                raw_anchor_va
            };
            let (lo_page, avail_bytes, off32) = self.page_entry_with_run(anchor_va);
            let c_span = self.const_u32(span);
            let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, c_span);
            (anchor_va, fits, (lo_page, off32, false))
        };
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.res.clear_bb_cse();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

        // Fast branch: ONE translation (or ZERO when loop-hoisted) covers all loads in the cluster
        // (`avail_bytes >= span` guarantees every byte in `[anchor_host, anchor_host + span)` is
        // mapped and fault-free).
        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let anchor_host = if fast_host_src.2 {
            self.op2(OP_I_ADD, self.ty_u64, fast_host_src.0, fast_host_src.1)
        } else {
            let off64 = self.zext64(fast_host_src.1);
            self.op2(OP_I_ADD, self.ty_u64, fast_host_src.0, off64)
        };
        let c0 = self.const_u32(0);
        for (&(op, vdata, off), &ir) in loads.iter().zip(&in_ranges) {
            let n = op.data_dwords() as u32;
            let delta = (off - min_off) as u64;
            if all_const_true || ir == self.const_true {
                let host = if delta == 0 {
                    anchor_host
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_host, c_d)
                };
                let vals = self.load_psb_dwords_direct_mode(host, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    self.set_vgpr(vdata.wrapping_add(k as u8), val);
                }
            } else if fault_free {
                let host = if delta == 0 {
                    anchor_host
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_host, c_d)
                };
                let vals = self.load_psb_dwords_direct_mode(host, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    let sel = self.select(self.ty_u32, ir, val, c0);
                    self.set_vgpr(vdata.wrapping_add(k as u8), sel);
                }
            } else {
                let (lbl_in, lbl_oob, lbl_m) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_m, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[ir, lbl_in, lbl_oob]));
                self.body.push(inst(OP_LABEL, &[lbl_in]));
                let host = if delta == 0 {
                    anchor_host
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_host, c_d)
                };
                let vals = self.load_psb_dwords_direct_mode(host, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    self.set_vgpr(vdata.wrapping_add(k as u8), val);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_oob]));
                for k in 0..n {
                    self.set_vgpr(vdata.wrapping_add(k as u8), c0);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_m]));
            }
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        // Slow branch: per-load fallback when the cluster straddles a non-contiguous boundary.
        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        for (&(op, vdata, off), &ir) in loads.iter().zip(&in_ranges) {
            let n = op.data_dwords() as u32;
            let delta = (off - min_off) as u64;
            if all_const_true || ir == self.const_true {
                let va = if delta == 0 {
                    anchor_va
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_va, c_d)
                };
                let vals = self.call_fallback_load_dwords(va, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    self.set_vgpr(vdata.wrapping_add(k as u8), val);
                }
            } else if fault_free {
                let va = if delta == 0 {
                    anchor_va
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_va, c_d)
                };
                let c0_64 = self.const_u64(0);
                let safe_va = self.select(self.ty_u64, ir, va, c0_64);
                let vals = self.call_fallback_load_dwords(safe_va, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    let sel = self.select(self.ty_u32, ir, val, c0);
                    self.set_vgpr(vdata.wrapping_add(k as u8), sel);
                }
            } else {
                let (lbl_in, lbl_oob, lbl_m) = (self.id(), self.id(), self.id());
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_m, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[ir, lbl_in, lbl_oob]));
                self.body.push(inst(OP_LABEL, &[lbl_in]));
                let va = if delta == 0 {
                    anchor_va
                } else {
                    let c_d = self.const_u64(delta);
                    self.op2(OP_I_ADD, self.ty_u64, anchor_va, c_d)
                };
                let vals = self.call_fallback_load_dwords(va, n, false);
                for (k, val) in vals.into_iter().enumerate() {
                    self.set_vgpr(vdata.wrapping_add(k as u8), val);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_oob]));
                for k in 0..n {
                    self.set_vgpr(vdata.wrapping_add(k as u8), c0);
                }
                self.body.push(inst(OP_BRANCH, &[lbl_m]));
                self.body.push(inst(OP_LABEL, &[lbl_m]));
            }
        }
        self.res.clear_bb_cse();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));

        if lbl_outer_merge != 0 {
            self.body.push(inst(OP_BRANCH, &[lbl_outer_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_outer_merge]));
        }
    }

    fn emit_mubuf_access(&mut self, op: MubufOp, vdata: u8, srsrc: u8, addr: u32) {
        // `buffer_{load,store}_format_*`: the element format comes from the descriptor at run
        // time (`emit/typed.rs`).
        if op.is_format() {
            if op.is_load() {
                self.emit_mubuf_load_format(op, vdata, srsrc, addr);
            } else {
                let data: Vec<u32> = (0..op.data_dwords()).map(|k| self.read_vgpr(vdata.wrapping_add(k))).collect();
                self.emit_mubuf_store_format(op, srsrc, addr, &data);
            }
            return;
        }
        if let Some((bytes, signed)) = op.sub_dword() {
            if op.is_load() {
                let val = self.load_sub_dword(addr, bytes, signed);
                self.set_vgpr(vdata, val);
            } else {
                let val = self.read_vgpr(vdata);
                self.store_sub_dword(addr, bytes, val);
            }
            return;
        }
        if op.is_load() {
            let vals = self.load_guest_dwords(addr, op.data_dwords() as u32);
            for (k, val) in vals.into_iter().enumerate() {
                self.set_vgpr(vdata.wrapping_add(k as u8), val);
            }
            return;
        }
        let vals: Vec<u32> = (0..op.data_dwords())
            .map(|k| self.read_vgpr(vdata.wrapping_add(k)))
            .collect();
        self.store_guest_dwords(addr, &vals);
    }

    /// Typed fetch: read the element bytes and convert each requested component to the
    /// 32-bit register value (`f32` bits for normalized / scaled / float formats, the
    /// integer for `UINT` / `SINT`). Missing components read `(0, 0, 0, 1)`.
    fn emit_mtbuf_load(&mut self, op: MtbufOp, vdata: u8, addr: u32, fmt: BufFormat) {
        // Element bytes as little-endian 32-bit chunks (byte-granular: elements are not
        // necessarily dword aligned).
        let total_bytes = fmt.bytes();
        let mut chunks = Vec::new();
        let mut done = 0u32;
        while done < total_bytes {
            let n = (total_bytes - done).min(4) as u8;
            let va = if done == 0 {
                addr
            } else {
                let c = self.const_u64(done as u64);
                self.op2(OP_I_ADD, self.ty_u64, addr, c)
            };
            chunks.push(self.load_sub_dword(va, n, false));
            done += 4;
        }

        let is_int = matches!(fmt.numeric, BufNumeric::Uint | BufNumeric::Sint);
        let mut bit_offset = 0u32;
        for c in 0..op.components() as u32 {
            let reg = vdata.wrapping_add(c as u8);
            if c >= fmt.components as u32 {
                let one = if is_int { 1 } else { 1.0f32.to_bits() };
                let val = self.const_u32(if c == 3 { one } else { 0 });
                self.set_vgpr(reg, val);
                continue;
            }
            let width = fmt.bits[c as usize] as u32;
            let chunk = chunks[(bit_offset / 32) as usize];
            let shift = bit_offset % 32;
            bit_offset += width;
            let raw = if width == 32 {
                chunk
            } else {
                let sh = if shift == 0 {
                    chunk
                } else {
                    let c_sh = self.const_u32(shift);
                    self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, chunk, c_sh)
                };
                self.u32_and_const(sh, (1u32 << width) - 1)
            };
            let sext = |s: &mut Self, v: u32| {
                if width == 32 {
                    v
                } else {
                    let c = s.const_u32(32 - width);
                    let up = s.op2(OP_SHIFT_LEFT_LOGICAL, s.ty_u32, v, c);
                    s.op2(OP_SHIFT_RIGHT_ARITHMETIC, s.ty_u32, up, c)
                }
            };
            let val = match fmt.numeric {
                BufNumeric::Uint => raw,
                BufNumeric::Sint => sext(self, raw),
                BufNumeric::Uscaled => {
                    let f = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, raw);
                    self.bitcast_u32(f)
                }
                BufNumeric::Sscaled => {
                    let s = sext(self, raw);
                    let f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, s);
                    self.bitcast_u32(f)
                }
                BufNumeric::Unorm => {
                    let f = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, raw);
                    let max = self.const_f32(((1u64 << width) - 1) as f32);
                    let n = self.op2(OP_F_DIV, self.ty_f32, f, max);
                    self.bitcast_u32(n)
                }
                BufNumeric::Snorm => {
                    let s = sext(self, raw);
                    let f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, s);
                    let max = self.const_f32(((1u64 << (width - 1)) - 1) as f32);
                    let n = self.op2(OP_F_DIV, self.ty_f32, f, max);
                    let neg1 = self.const_f32(-1.0);
                    let clamped = self.glsl(self.ty_f32, GLSL_NMAX, &[n, neg1]);
                    self.bitcast_u32(clamped)
                }
                BufNumeric::Float => match width {
                    32 => raw,
                    _ => {
                        // 16-bit half, or the unsigned 11 / 10-bit small floats (5-bit
                        // exponent; mantissa left-aligned into a half's 10 bits).
                        let half = if width == 16 {
                            raw
                        } else {
                            let c = self.const_u32(15 - width);
                            self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, c)
                        };
                        let v2 = self.glsl(self.ty_v2f32, GLSL_UNPACK_HALF_2X16, &[half]);
                        let f = self.id();
                        self.body
                            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, v2, 0]));
                        self.bitcast_u32(f)
                    }
                },
            };
            self.set_vgpr(reg, val);
        }
    }

    // ------------------------------------------------------------------------------------
    // Images
    // ------------------------------------------------------------------------------------

    /// The runtime array of images of `dim` (sampled or storage), declared on first use.
    fn image_array(&mut self, dim: MimgDim, storage: bool) -> ImageArray {
        let kind = if storage {
            ResourceKind::StorageImage
        } else {
            ResourceKind::SampledImage
        };
        if let Some((_, arr)) = self
            .res
            .images
            .iter()
            .find(|(b, _)| b.kind == kind && b.dim == Some(dim))
        {
            return *arr;
        }
        let (spv_dim, arrayed, ms) = image_shape(dim, storage);
        self.require_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        if storage {
            self.require_cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
            self.require_cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            if spv_dim == DIM_1D {
                self.require_cap(CAP_IMAGE_1D);
            }
            if ms == 1 {
                self.require_cap(CAP_STORAGE_IMAGE_MULTISAMPLE);
            }
        } else {
            self.require_cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
            if spv_dim == DIM_1D {
                self.require_cap(CAP_SAMPLED_1D);
            }
            if spv_dim == DIM_CUBE {
                self.require_cap(CAP_SAMPLED_CUBE_ARRAY);
            }
        }
        // A SPIR-V image type with identical parameters may only be declared once, so reuse an
        // earlier declaration with the same `(spv_dim, arrayed, ms)` shape.
        let shared = self
            .res
            .images
            .iter()
            .find(|(b, _)| {
                b.kind == kind && b.dim.is_some_and(|d| image_shape(d, storage) == (spv_dim, arrayed, ms))
            })
            .map(|(_, prev)| prev.ty_image);
        let ty_image = match shared {
            Some(t) => t,
            None => {
                let t = self.id();
                self.types_consts.push(inst(
                    OP_TYPE_IMAGE,
                    &[
                        t,
                        self.ty_f32,
                        spv_dim,
                        0, // not a depth image
                        arrayed,
                        ms,
                        if storage { 2 } else { 1 },
                        0, // format Unknown
                    ],
                ));
                t
            }
        };
        let binding = ResourceBinding {
            set: RESOURCE_DESCRIPTOR_SET,
            binding: dim.to_bits() + if storage { 8 } else { 0 },
            kind,
            dim: Some(dim),
        };
        let arr = self.descriptor_array(ty_image, binding.binding);
        self.res.images.push((binding, arr));
        arr
    }

    fn descriptor_array(&mut self, ty_elem: u32, binding: u32) -> ImageArray {
        let ty_arr = self.id();
        self.types_consts
            .push(inst(OP_TYPE_RUNTIME_ARRAY, &[ty_arr, ty_elem]));
        let ty_ptr_arr = self.id();
        self.types_consts.push(inst(
            OP_TYPE_POINTER,
            &[ty_ptr_arr, SC_UNIFORM_CONSTANT, ty_arr],
        ));
        let ty_ptr_elem = self.ptr_type(SC_UNIFORM_CONSTANT, ty_elem);
        let var = self.id();
        self.types_consts
            .push(inst(OP_VARIABLE, &[ty_ptr_arr, var, SC_UNIFORM_CONSTANT]));
        self.annotations.push(inst(
            OP_DECORATE,
            &[var, DEC_DESCRIPTOR_SET, RESOURCE_DESCRIPTOR_SET],
        ));
        self.annotations
            .push(inst(OP_DECORATE, &[var, DEC_BINDING, binding]));
        self.interface.push(var);
        ImageArray {
            var,
            ty_image: ty_elem,
            ty_ptr_elem,
        }
    }

    fn sampler_array(&mut self) -> ImageArray {
        if let Some(arr) = self.res.sampler {
            return arr;
        }
        self.require_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        self.require_cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
        let ty_sampler = self.id();
        self.types_consts.push(inst(OP_TYPE_SAMPLER, &[ty_sampler]));
        let arr = self.descriptor_array(ty_sampler, SAMPLER_BINDING);
        self.res.sampler = Some(arr);
        arr
    }

    /// Index into the sampler array for the sampler descriptor in `s[ssamp..ssamp + 4]`.
    ///
    /// Four compile-time constant dwords are an immediate hardware sampler state: it is
    /// recorded and mapped to its fixed bindless slot (`0..=3`: linear/clamp, linear/wrap,
    /// point/clamp, point/wrap). Otherwise the descriptor is checked at run time: genuine
    /// frontend handles (`d0 < COMPARE_SAMPLER_OFFSET`, `d1 < 0x1000`, `d2 < 0x10_0000`) use
    /// `d0`; dynamically-selected inline RDNA descriptors decode `(linear, wrap)` into `0..=3`,
    /// and out-of-range host handles fall back to [`INLINE_SAMPLER_SLOT`]. A non-compare lookup
    /// never indexes into the compare-twin half (`>= COMPARE_SAMPLER_OFFSET`).
    fn sampler_slot_index(&mut self, ssamp: u8) -> u32 {
        if let Some(words) = self.const_sgpr_words::<4>(ssamp) {
            if !self.res.inline_samplers.contains(&words) {
                self.res.inline_samplers.push(words);
            }
            return self.const_u32(inline_sampler_slot(words));
        }
        let d0 = self.read_sgpr(ssamp);
        let d1 = self.read_sgpr(ssamp.wrapping_add(1));
        let d2 = self.read_sgpr(ssamp.wrapping_add(2));
        if self.ssa_active
            && self.fast_codegen
            && let Some(&slot) = self.res.bb_sampler_slot.get(&[d0, d1, d2])
        {
            return slot;
        }
        let limit = self.const_u32(COMPARE_SAMPLER_OFFSET);
        let in_range = self.op2(OP_U_LESS_THAN, self.ty_bool, d0, limit);
        let c_d1_lim = self.const_u32(0x1000);
        let c_d2_lim = self.const_u32(0x0010_0000);
        let d1_host = self.op2(OP_U_LESS_THAN, self.ty_bool, d1, c_d1_lim);
        let d2_host = self.op2(OP_U_LESS_THAN, self.ty_bool, d2, c_d2_lim);
        let desc_host = self.op2(OP_LOGICAL_AND, self.ty_bool, d1_host, d2_host);
        let is_host = self.op2(OP_LOGICAL_AND, self.ty_bool, in_range, desc_host);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c20 = self.const_u32(20);
        let filt = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d2, c20);
        let lin_bits = self.u32_and_const(filt, 0x5);
        let is_linear = self.op2(OP_I_NOT_EQUAL, self.ty_bool, lin_bits, c0);
        let clamp_x = self.u32_and_const(d0, 0x7);
        let is_wrap = self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, clamp_x, c1);
        let base = self.select(self.ty_u32, is_linear, c0, c2);
        let add = self.select(self.ty_u32, is_wrap, c1, c0);
        let decoded = self.op2(OP_I_ADD, self.ty_u32, base, add);
        let default_slot = self.const_u32(INLINE_SAMPLER_SLOT);
        let fallback = self.select(self.ty_u32, desc_host, default_slot, decoded);
        let slot = self.select(self.ty_u32, is_host, d0, fallback);
        let slot = self.subgroup_broadcast_first_u32(slot);
        if self.ssa_active && self.fast_codegen {
            self.res.bb_sampler_slot.insert([d0, d1, d2], slot);
        }
        slot
    }

    /// Bindless image index held in `s[srsrc]` (dword 0 of the guest image descriptor),
    /// range-checked against the slot count of binding `dim + 8·storage`: an index past the
    /// array reads slot 0 (see [`SAMPLED_IMAGE_ARRAY_SLOTS`]). When the diagnostics buffer is
    /// bound (`diag_bda != 0`) an active lane with an out-of-range index also counts it and
    /// stores the first hit at [`DIAG_IMAGE_OOB_COUNT`].
    fn image_slot_index(&mut self, srsrc: u8, dim: MimgDim, storage: bool, pc_bytes: u32) -> u32 {
        let index = self.read_sgpr(srsrc);
        let mode = u8::from(storage);
        if self.ssa_active
            && self.fast_codegen
            && !self.emit_diag
            && let Some(&slot) = self.res.bb_image_slot.get(&(index, mode))
        {
            return slot;
        }
        let slots = self.const_u32(if storage { STORAGE_IMAGE_ARRAY_SLOTS } else { SAMPLED_IMAGE_ARRAY_SLOTS });
        let in_range = self.op2(OP_U_LESS_THAN, self.ty_bool, index, slots);
        let binding = dim.to_bits() + if storage { 8 } else { 0 };
        self.report_image_oob(in_range, index, binding, pc_bytes);
        let zero = self.const_u32(0);
        let slot = self.select(self.ty_u32, in_range, index, zero);
        let slot = self.subgroup_broadcast_first_u32(slot);
        if self.ssa_active && self.fast_codegen && !self.emit_diag {
            self.res.bb_image_slot.insert((index, mode), slot);
        }
        slot
    }

    fn report_image_oob(&mut self, in_range: u32, index: u32, binding: u32, pc_bytes: u32) {
        if !self.emit_diag {
            return;
        }
        self.res.clear_bb_cse();
        let out = self.id();
        self.body.push(inst(OP_LOGICAL_NOT, &[self.ty_bool, out, in_range]));
        let active = self.emit_lane_active();
        let c0_64 = self.const_u64(0);
        let has_diag = self.op2(OP_I_NOT_EQUAL, self.ty_bool, self.val_diag_bda, c0_64);
        let t = self.op2(OP_LOGICAL_AND, self.ty_bool, out, active);
        let trig = self.op2(OP_LOGICAL_AND, self.ty_bool, t, has_diag);
        let lbl_hit = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[trig, lbl_hit, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_hit]));
        let c_cnt = self.const_u64(DIAG_IMAGE_OOB_COUNT);
        let cnt_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_cnt);
        let p_cnt = self.psb_u32_ptr(cnt_addr);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let prev = self.id();
        self.body.push(inst(OP_ATOMIC_I_ADD, &[self.ty_u32, prev, p_cnt, c_dev, c_sem, c1]));
        let c0 = self.const_u32(0);
        let first = self.op2(OP_I_EQUAL, self.ty_bool, prev, c0);
        let lbl_first = self.id();
        let lbl_after = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_after, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_first, lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_first]));
        let c_pc = self.const_u32(pc_bytes);
        let c_bind = self.const_u32(binding);
        for (off, val) in [
            (DIAG_IMAGE_OOB_SHADER, self.val_shader_id),
            (DIAG_IMAGE_OOB_PC, c_pc),
            (DIAG_IMAGE_OOB_INDEX, index),
            (DIAG_IMAGE_OOB_BINDING, c_bind),
        ] {
            let c_off = self.const_u64(off);
            let addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_off);
            self.store_psb_u32(addr, val);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_after]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    pub(super) fn report_stray_store(&mut self, stray: u32, guest_va: u32, count_off: u64) {
        if !self.emit_diag {
            return;
        }
        self.res.clear_bb_cse();
        let active = self.emit_lane_active();
        let c0_64 = self.const_u64(0);
        let has_diag = self.op2(OP_I_NOT_EQUAL, self.ty_bool, self.val_diag_bda, c0_64);
        let t = self.op2(OP_LOGICAL_AND, self.ty_bool, stray, active);
        let trig = self.op2(OP_LOGICAL_AND, self.ty_bool, t, has_diag);
        let lbl_hit = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[trig, lbl_hit, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_hit]));
        let c_cnt = self.const_u64(count_off);
        let cnt_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_cnt);
        let p_cnt = self.psb_u32_ptr(cnt_addr);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let prev = self.id();
        self.body.push(inst(OP_ATOMIC_I_ADD, &[self.ty_u32, prev, p_cnt, c_dev, c_sem, c1]));
        let c0 = self.const_u32(0);
        let first = self.op2(OP_I_EQUAL, self.ty_bool, prev, c0);
        let lbl_first = self.id();
        let lbl_after = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_after, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_first, lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_first]));
        let lo = self.u64_lo(guest_va);
        let hi = self.u64_hi(guest_va);
        for (off, val) in [(count_off + 4, self.val_shader_id), (count_off + 8, lo), (count_off + 12, hi)] {
            let c_off = self.const_u64(off);
            let addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_off);
            self.store_psb_u32(addr, val);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_after]));
        self.body.push(inst(OP_LABEL, &[lbl_after]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Sampler index of the compare twin of `index` (see [`COMPARE_SAMPLER_OFFSET`]).
    fn compare_twin(&mut self, index: u32) -> u32 {
        let half = self.const_u32(COMPARE_SAMPLER_OFFSET);
        let low = self.op2(OP_U_LESS_THAN, self.ty_bool, index, half);
        let twin = self.op2(OP_I_ADD, self.ty_u32, index, half);
        self.select(self.ty_u32, low, twin, index)
    }

    /// Load element `index` of a descriptor array.
    fn load_descriptor(&mut self, arr: ImageArray, index: u32) -> u32 {
        let ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[arr.ty_ptr_elem, ptr, arr.var, index],
        ));
        self.op1(OP_LOAD, arr.ty_image, ptr)
    }

    /// Vector (or scalar for `n == 1`) built from `comps`.
    fn build_vec(&mut self, elem: u32, comps: &[u32]) -> u32 {
        if comps.len() == 1 {
            return comps[0];
        }
        let ty = self.vec_type(elem, comps.len() as u32);
        let r = self.id();
        let mut ops = vec![ty, r];
        ops.extend_from_slice(comps);
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &ops));
        r
    }

    /// `n` float address components from `regs[start..]`: one `f32` per VGPR, or (`a16`)
    /// two `f16` halves per VGPR, low half first. Returns the values and the VGPRs used.
    fn mimg_f32_list(&mut self, regs: &[u8], start: usize, n: usize, a16: bool) -> (Vec<u32>, usize) {
        if !a16 {
            let v = (0..n).map(|k| self.vgpr_f32(regs[start + k])).collect();
            return (v, n);
        }
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let raw = self.read_vgpr(regs[start + k / 2]);
            let h = if k % 2 == 0 {
                raw
            } else {
                let c16 = self.const_u32(16);
                self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
            };
            out.push(self.f16_to_f32(h));
        }
        (out, n.div_ceil(2))
    }

    /// `OpSampledImage` of `image` and `sampler` (the sampled-image type declared once).
    fn combined_image(&mut self, ty_image: u32, image: u32, sampler: u32) -> u32 {
        let ty_sampled = match self.res.sampled_image_types.get(&ty_image) {
            Some(&t) => t,
            None => {
                let t = self.id();
                self.types_consts
                    .push(inst(OP_TYPE_SAMPLED_IMAGE, &[t, ty_image]));
                self.res.sampled_image_types.insert(ty_image, t);
                t
            }
        };
        self.op2(OP_SAMPLED_IMAGE, ty_sampled, image, sampler)
    }

    /// `Offset` image operand of a gather from the packed MIMG offset dword
    /// (`x = [5:0]`, `y = [13:8]`, 6-bit signed).
    fn gather_offset_operand(&mut self, packed: u32) -> [u32; 2] {
        self.require_cap(CAP_IMAGE_GATHER_EXTENDED);
        let x = self.bfx(packed, 0, 6, true);
        let y = self.bfx(packed, 8, 6, true);
        let v = self.build_vec(self.ty_u32, &[x, y]);
        [IMG_OP_OFFSET, v]
    }

    fn vgpr_f32(&mut self, v: u8) -> u32 {
        self.read_vgpr_f32(v)
    }

    /// Reconstruct `(dx, dy, dz, slice_f, face_u32)` for Vulkan `CubeArray` sampling as the
    /// exact inverse of `emit/m6.rs` `v_cubesc` / `v_cubetc` / `v_cubeid` (`sc = sc_raw /
    /// (2*|ma|) + 1.5`, `tc = tc_raw / (2*|ma|) + 1.5`, `z = float(slice * 8 + face)`).
    fn cube_coord_to_dir_and_slice(&mut self, sc: u32, tc: u32, z_f: u32) -> (u32, u32, u32, u32, u32) {
        let f_1_5 = self.const_f32(1.5);
        let f_2 = self.const_f32(2.0);
        let f_0 = self.const_f32(0.0);
        let f_half = self.const_f32(0.5);
        let pos1 = self.const_f32(1.0);
        let neg1 = self.const_f32(-1.0);

        let sc_m = self.op2(OP_F_SUB, self.ty_f32, sc, f_1_5);
        let tc_m = self.op2(OP_F_SUB, self.ty_f32, tc, f_1_5);
        let u = self.op2(OP_F_MUL, self.ty_f32, sc_m, f_2);
        let v = self.op2(OP_F_MUL, self.ty_f32, tc_m, f_2);
        let nu = self.op1(OP_F_NEGATE, self.ty_f32, u);
        let nv = self.op1(OP_F_NEGATE, self.ty_f32, v);

        let z_round = self.op2(OP_F_ADD, self.ty_f32, z_f, f_half);
        let z_fl = self.glsl(self.ty_f32, GLSL_FLOOR, &[z_round]);
        let z_pos = self.glsl(self.ty_f32, GLSL_NMAX, &[z_fl, f_0]);
        let z_int = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, z_pos);
        let face = self.u32_and_const(z_int, 7);
        let c3 = self.const_u32(3);
        let slice_u = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, z_int, c3);
        let slice_f = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, slice_u);

        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c4 = self.const_u32(4);
        let is0 = self.op2(OP_I_EQUAL, self.ty_bool, face, c0);
        let is1 = self.op2(OP_I_EQUAL, self.ty_bool, face, c1);
        let is2 = self.op2(OP_I_EQUAL, self.ty_bool, face, c2);
        let is3 = self.op2(OP_I_EQUAL, self.ty_bool, face, c3);
        let is4 = self.op2(OP_I_EQUAL, self.ty_bool, face, c4);

        // Face 0 (+X): (+1, -v, -u)   Face 1 (-X): (-1, -v, +u)
        // Face 2 (+Y): (+u, +1, +v)   Face 3 (-Y): (+u, -1, -v)
        // Face 4 (+Z): (+u, -v, +1)   Face 5 (-Z): (-u, -v, -1)
        let dx = self.select(self.ty_f32, is4, u, nu);
        let dx = self.select(self.ty_f32, is3, u, dx);
        let dx = self.select(self.ty_f32, is2, u, dx);
        let dx = self.select(self.ty_f32, is1, neg1, dx);
        let dx = self.select(self.ty_f32, is0, pos1, dx);

        let dy = self.select(self.ty_f32, is3, neg1, nv);
        let dy = self.select(self.ty_f32, is2, pos1, dy);

        let dz = self.select(self.ty_f32, is4, pos1, neg1);
        let dz = self.select(self.ty_f32, is3, nv, dz);
        let dz = self.select(self.ty_f32, is2, v, dz);
        let dz = self.select(self.ty_f32, is1, u, dz);
        let dz = self.select(self.ty_f32, is0, nu, dz);

        (dx, dy, dz, slice_f, face)
    }

    /// Map a 2D face-UV gradient `(dsc, dtc)` into a 3D tangent vector for cube `face` (`0..=5`)
    /// (Jacobian of [`Self::cube_coord_to_dir_and_slice`] w.r.t. `(sc, tc)`).
    fn cube_grad_2d_to_3d(&mut self, dsc: u32, dtc: u32, face: u32) -> [u32; 3] {
        let f_2 = self.const_f32(2.0);
        let f_0 = self.const_f32(0.0);
        let du = self.op2(OP_F_MUL, self.ty_f32, dsc, f_2);
        let dv = self.op2(OP_F_MUL, self.ty_f32, dtc, f_2);
        let ndu = self.op1(OP_F_NEGATE, self.ty_f32, du);
        let ndv = self.op1(OP_F_NEGATE, self.ty_f32, dv);

        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let is0 = self.op2(OP_I_EQUAL, self.ty_bool, face, c0);
        let is1 = self.op2(OP_I_EQUAL, self.ty_bool, face, c1);
        let is2 = self.op2(OP_I_EQUAL, self.ty_bool, face, c2);
        let is3 = self.op2(OP_I_EQUAL, self.ty_bool, face, c3);
        let is4 = self.op2(OP_I_EQUAL, self.ty_bool, face, c4);

        let gx = self.select(self.ty_f32, is4, du, ndu);
        let gx = self.select(self.ty_f32, is3, du, gx);
        let gx = self.select(self.ty_f32, is2, du, gx);
        let gx = self.select(self.ty_f32, is1, f_0, gx);
        let gx = self.select(self.ty_f32, is0, f_0, gx);

        let gy = self.select(self.ty_f32, is3, f_0, ndv);
        let gy = self.select(self.ty_f32, is2, f_0, gy);

        let gz = self.select(self.ty_f32, is3, ndv, f_0);
        let gz = self.select(self.ty_f32, is2, dv, gz);
        let gz = self.select(self.ty_f32, is1, du, gz);
        let gz = self.select(self.ty_f32, is0, ndu, gz);

        [gx, gy, gz]
    }

    /// Convert an RDNA cube Z integer (`slice * 8 + face`) to a 2D-array layer (`slice * 6 + face`).
    fn cube_z_to_d2array_layer(&mut self, z_int: u32) -> u32 {
        let face = self.u32_and_const(z_int, 7);
        let c3 = self.const_u32(3);
        let slice = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, z_int, c3);
        let c6 = self.const_u32(6);
        let base = self.op2(OP_I_MUL, self.ty_u32, slice, c6);
        self.op2(OP_I_ADD, self.ty_u32, base, face)
    }

    /// `MIMG` sample / gather / fetch / store through the descriptor-indexed bindings.
    pub(super) fn emit_mimg(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        m: &MimgInst,
    ) -> Result<(), EmitError> {
        let unsupported = || Err(unimplemented(pc_bytes, inst_ref));
        if m.op.is_atomic() && !m.tfe && !m.lwe && !m.d16 {
            return self.emit_image_atomic(pc_bytes, inst_ref, m);
        }
        if m.op.is_bvh() {
            return self.emit_bvh_intersect_ray(pc_bytes, inst_ref, m);
        }
        if m.op.is_atomic() || m.tfe || m.lwe {
            return unsupported();
        }
        let regs = m.address_registers();
        if regs.len() < m.address_dwords() as usize {
            return unsupported();
        }
        let (_, _, ms) = image_shape(m.dim, false);
        let coords = m.dim.coord_count() as usize;
        // a16: the address components are packed two per VGPR (low half first).
        let a16_half = |b: &mut Self, k: usize| -> u32 {
            let raw = b.read_vgpr(regs[k / 2]);
            if k % 2 == 0 {
                b.u32_and_const(raw, 0xFFFF)
            } else {
                let c16 = b.const_u32(16);
                b.op2(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, raw, c16)
            }
        };

        if let Some(mods) = m.op.sample_mods() {
            // Multisampled images cannot be sampled, and a dynamic texel offset is only valid
            // on gathers (`ImageGatherExtended`), never on a cube. LOD clamps (`_cl`) use the
            // `MinLod` image operand (the runtime enables `shaderResourceMinLod`).
            // Diagnosis switch `HAMLET_NO_LOD_CLAMP=1`: reject `_cl` as before phase 2C.
            let no_cl = mods.lod_clamp && std::env::var("HAMLET_NO_LOD_CLAMP").is_ok_and(|v| v == "1");
            if (mods.offset && (!mods.gather || m.dim == MimgDim::Cube)) || m.unrm || ms == 1 || no_cl {
                return unsupported();
            }
            // Address operand order: [offset] [bias] [compare] [gradients] coords [lod].
            // Under a16, offset / bias / compare keep one dword each (bias is an f16 in
            // [15:0]); gradients and coords + lod are packed two halves per dword.
            let mut r = 0usize;
            let offset = if mods.offset {
                r += 1;
                Some(self.read_vgpr(regs[r - 1]))
            } else {
                None
            };
            let bias = if mods.bias {
                let raw = self.read_vgpr(regs[r]);
                r += 1;
                Some(if m.a16 {
                    self.f16_to_f32(raw)
                } else {
                    self.bitcast_f32(raw)
                })
            } else {
                None
            };
            let dref = if mods.compare {
                r += 1;
                Some(self.vgpr_f32(regs[r - 1]))
            } else {
                None
            };
            let grads = if mods.grad {
                let n = m.dim.gradient_count() as usize;
                let (dx, used) = self.mimg_f32_list(&regs, r, n, m.a16);
                r += used;
                let (dy, used) = self.mimg_f32_list(&regs, r, n, m.a16);
                r += used;
                Some((dx, dy))
            } else {
                None
            };
            // Body: coords, then LOD (`_l`), then the LOD clamp (`_cl`).
            let (body, _) = self.mimg_f32_list(
                &regs,
                r,
                coords + usize::from(mods.lod) + usize::from(mods.lod_clamp),
                m.a16,
            );
            let coord_comps: Vec<u32> = body[..coords].to_vec();
            let lod = mods.lod.then(|| body[coords]);
            let lod_clamp = mods.lod_clamp.then(|| body[coords + usize::from(mods.lod)]);
            let image_index = self.image_slot_index(m.srsrc, m.dim, false, pc_bytes);
            let images = self.image_array(m.dim, false);
            let image = self.load_descriptor(images, image_index);
            let ty_v4f32 = self.vec_type(self.ty_f32, 4);

            // SPIR-V `OpImageGather` has no `Lod` operand and always gathers from mip 0.
            // Lower `Gather4L` / `Gather4LO` (explicit LOD, non-dref, 2D / 2D-array) via
            // 4x `OpImageFetch` at the clamped mip level with `OpImageQueryLevels` +
            // `OpImageQuerySizeLod` and exact RDNA2/D3D12/Vulkan gather4 order `(0,1),(1,1),(1,0),(0,0)`.
            if mods.gather && dref.is_none() && let Some(lod_f) = lod && matches!(m.dim, MimgDim::D2 | MimgDim::D2Array) {
                self.require_cap(CAP_IMAGE_QUERY);
                let c0 = self.const_u32(0);
                let c1 = self.const_u32(1);
                let f0 = self.const_f32(0.0);
                let f_half = self.const_f32(0.5);
                let levels = self.op1(OP_IMAGE_QUERY_LEVELS, self.ty_u32, image);
                let max_mip_raw = self.op2(OP_I_SUB, self.ty_u32, levels, c1);
                let max_mip = self.glsl(self.ty_u32, GLSL_SMAX, &[max_mip_raw, c0]);
                let max_mip_f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, max_mip);
                let lod_round = self.op2(OP_F_ADD, self.ty_f32, lod_f, f_half);
                let lod_fl = self.glsl(self.ty_f32, GLSL_FLOOR, &[lod_round]);
                let lod_lo = self.glsl(self.ty_f32, GLSL_NMAX, &[lod_fl, f0]);
                let lod_cl = self.glsl(self.ty_f32, GLSL_NMIN, &[lod_lo, max_mip_f]);
                let mip_i = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, lod_cl);
                let mip_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[mip_i, c0]);
                let mip = self.glsl(self.ty_u32, GLSL_SMIN, &[mip_lo, max_mip]);

                let is_array = m.dim == MimgDim::D2Array;
                let ty_size = self.vec_type(self.ty_u32, if is_array { 3 } else { 2 });
                let size = self.id();
                self.body.push(inst(OP_IMAGE_QUERY_SIZE_LOD, &[ty_size, size, image, mip]));
                let mw = self.id();
                let mh = self.id();
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, mw, size, 0]));
                self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, mh, size, 1]));
                let layer = if is_array {
                    let layers = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, layers, size, 2]));
                    let max_l_raw = self.op2(OP_I_SUB, self.ty_u32, layers, c1);
                    let max_l = self.glsl(self.ty_u32, GLSL_SMAX, &[max_l_raw, c0]);
                    let max_l_f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, max_l);
                    let zr = self.op2(OP_F_ADD, self.ty_f32, coord_comps[2], f_half);
                    let zf = self.glsl(self.ty_f32, GLSL_FLOOR, &[zr]);
                    let zlo = self.glsl(self.ty_f32, GLSL_NMAX, &[zf, f0]);
                    let zcl = self.glsl(self.ty_f32, GLSL_NMIN, &[zlo, max_l_f]);
                    let zi = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, zcl);
                    let z_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[zi, c0]);
                    Some(self.glsl(self.ty_u32, GLSL_SMIN, &[z_lo, max_l]))
                } else {
                    None
                };

                let mw_f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, mw);
                let mh_f = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, mh);
                let f_neg_lim = self.const_f32(-1.0e7);
                let f_pos_lim = self.const_f32(1.0e7);
                let fx = self.op2(OP_F_MUL, self.ty_f32, coord_comps[0], mw_f);
                let fy = self.op2(OP_F_MUL, self.ty_f32, coord_comps[1], mh_f);
                let fx_s = self.op2(OP_F_SUB, self.ty_f32, fx, f_half);
                let fy_s = self.op2(OP_F_SUB, self.ty_f32, fy, f_half);
                let fx_fl = self.glsl(self.ty_f32, GLSL_FLOOR, &[fx_s]);
                let fy_fl = self.glsl(self.ty_f32, GLSL_FLOOR, &[fy_s]);
                let fx_lo = self.glsl(self.ty_f32, GLSL_NMAX, &[fx_fl, f_neg_lim]);
                let fy_lo = self.glsl(self.ty_f32, GLSL_NMAX, &[fy_fl, f_neg_lim]);
                let fx_c = self.glsl(self.ty_f32, GLSL_NMIN, &[fx_lo, f_pos_lim]);
                let fy_c = self.glsl(self.ty_f32, GLSL_NMIN, &[fy_lo, f_pos_lim]);
                let mut tx = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, fx_c);
                let mut ty = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, fy_c);
                if let Some(packed) = offset {
                    let ox = self.bfx(packed, 0, 6, true);
                    let oy = self.bfx(packed, 8, 6, true);
                    tx = self.op2(OP_I_ADD, self.ty_u32, tx, ox);
                    ty = self.op2(OP_I_ADD, self.ty_u32, ty, oy);
                }
                let max_x_raw = self.op2(OP_I_SUB, self.ty_u32, mw, c1);
                let max_y_raw = self.op2(OP_I_SUB, self.ty_u32, mh, c1);
                let max_x = self.glsl(self.ty_u32, GLSL_SMAX, &[max_x_raw, c0]);
                let max_y = self.glsl(self.ty_u32, GLSL_SMAX, &[max_y_raw, c0]);
                let tx1 = self.op2(OP_I_ADD, self.ty_u32, tx, c1);
                let ty1 = self.op2(OP_I_ADD, self.ty_u32, ty, c1);
                let x0_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[tx, c0]);
                let x1_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[tx1, c0]);
                let y0_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[ty, c0]);
                let y1_lo = self.glsl(self.ty_u32, GLSL_SMAX, &[ty1, c0]);
                let x0 = self.glsl(self.ty_u32, GLSL_SMIN, &[x0_lo, max_x]);
                let x1 = self.glsl(self.ty_u32, GLSL_SMIN, &[x1_lo, max_x]);
                let y0 = self.glsl(self.ty_u32, GLSL_SMIN, &[y0_lo, max_y]);
                let y1 = self.glsl(self.ty_u32, GLSL_SMIN, &[y1_lo, max_y]);

                let comp = m.dmask.trailing_zeros().min(3);
                let mut taps = [0u32; 4];
                for (k, (cx, cy)) in [(x0, y1), (x1, y1), (x1, y0), (x0, y0)].into_iter().enumerate() {
                    let ci = match layer {
                        Some(lz) => self.build_vec(self.ty_u32, &[cx, cy, lz]),
                        None => self.build_vec(self.ty_u32, &[cx, cy]),
                    };
                    let fetched = self.id();
                    self.body.push(inst(OP_IMAGE_FETCH, &[ty_v4f32, fetched, image, ci, IMG_OP_LOD, mip]));
                    let ch = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, ch, fetched, comp]));
                    taps[k] = ch;
                }
                let texels = self.id();
                self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &[ty_v4f32, texels, taps[0], taps[1], taps[2], taps[3]]));
                let gather = MimgInst { dmask: 0xF, ..*m };
                self.write_image_result(&gather, texels, false);
                return Ok(());
            }

            let sampler_index = self.sampler_slot_index(m.ssamp);
            let sampler_index = if dref.is_some() { self.compare_twin(sampler_index) } else { sampler_index };
            let samplers = self.sampler_array();
            let sampler = self.load_descriptor(samplers, sampler_index);
            let combined = self.combined_image(images.ty_image, image, sampler);
            let (coord, cube_face) = if m.dim == MimgDim::Cube {
                let (dx, dy, dz, slice_f, face) =
                    self.cube_coord_to_dir_and_slice(coord_comps[0], coord_comps[1], coord_comps[2]);
                (self.build_vec(self.ty_f32, &[dx, dy, dz, slice_f]), Some(face))
            } else {
                (self.build_vec(self.ty_f32, &coord_comps), None)
            };

            if mods.gather {
                let texels = self.id();
                match dref {
                    Some(d) => {
                        let mut ops = vec![ty_v4f32, texels, combined, coord, d];
                        if let Some(o) = offset {
                            ops.extend(self.gather_offset_operand(o));
                        }
                        self.body.push(inst(OP_IMAGE_DREF_GATHER, &ops));
                    }
                    None => {
                        let component = self.const_u32(m.dmask.trailing_zeros().min(3));
                        let mut ops = vec![ty_v4f32, texels, combined, coord, component];
                        if let Some(o) = offset {
                            ops.extend(self.gather_offset_operand(o));
                        }
                        self.body.push(inst(OP_IMAGE_GATHER, &ops));
                    }
                }
                let gather = MimgInst { dmask: 0xF, ..*m };
                self.write_image_result(&gather, texels, false);
                return Ok(());
            }

            // Implicit derivatives exist only in fragment shaders; elsewhere the hardware
            // samples the base level.
            let implicit =
                !mods.lod && !mods.lod_zero && !mods.grad && self.stage == ShaderStage::Pixel;
            let has_grads = grads.is_some();
            // `MinLod` is only valid with implicit LOD or `Grad`; an explicit LOD is clamped
            // with `max(lod, clamp)` instead (the same LOD the hardware selects).
            let mut operands: Vec<u32> = Vec::new();
            if implicit {
                let mask = if bias.is_some() { IMG_OP_BIAS } else { 0 }
                    | if lod_clamp.is_some() { IMG_OP_MIN_LOD } else { 0 };
                if mask != 0 {
                    operands.push(mask);
                    operands.extend(bias);
                    operands.extend(lod_clamp);
                }
            } else if let Some((dx, dy)) = grads {
                let (vdx, vdy) = if let Some(face) = cube_face {
                    let gdx = self.cube_grad_2d_to_3d(dx[0], dx[1], face);
                    let gdy = self.cube_grad_2d_to_3d(dy[0], dy[1], face);
                    (self.build_vec(self.ty_f32, &gdx), self.build_vec(self.ty_f32, &gdy))
                } else {
                    (self.build_vec(self.ty_f32, &dx), self.build_vec(self.ty_f32, &dy))
                };
                let mask = IMG_OP_GRAD | if lod_clamp.is_some() { IMG_OP_MIN_LOD } else { 0 };
                operands.extend([mask, vdx, vdy]);
                operands.extend(lod_clamp);
            } else {
                let mut l = match lod {
                    Some(l) => l,
                    None => self.const_f32(0.0),
                };
                if let Some(c) = lod_clamp {
                    l = self.glsl(self.ty_f32, GLSL_FMAX, &[l, c]);
                }
                operands.extend([IMG_OP_LOD, l]);
            }
            if lod_clamp.is_some() && (implicit || has_grads) {
                self.require_cap(CAP_MIN_LOD);
            }
            let result = self.id();
            let mut ops = vec![0, result, combined, coord];
            let (opcode, scalar) = match (dref, implicit) {
                (Some(d), true) => {
                    ops.push(d);
                    (OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, true)
                }
                (Some(d), false) => {
                    ops.push(d);
                    (OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, true)
                }
                (None, true) => (OP_IMAGE_SAMPLE_IMPLICIT_LOD, false),
                (None, false) => (OP_IMAGE_SAMPLE_EXPLICIT_LOD, false),
            };
            ops[0] = if scalar { self.ty_f32 } else { ty_v4f32 };
            ops.extend(operands);
            self.body.push(inst(opcode, &ops));
            self.write_image_result(m, result, scalar);
            return Ok(());
        }

        if m.op == MimgOp::GetLod {
            // (clamped mip level, unclamped LOD) from implicit derivatives: fragment only.
            if self.stage != ShaderStage::Pixel || ms == 1 {
                return unsupported();
            }
            let image_index = self.image_slot_index(m.srsrc, m.dim, false, pc_bytes);
            let sampler_index = self.sampler_slot_index(m.ssamp);
            let images = self.image_array(m.dim, false);
            let samplers = self.sampler_array();
            let image = self.load_descriptor(images, image_index);
            let sampler = self.load_descriptor(samplers, sampler_index);
            let combined = self.combined_image(images.ty_image, image, sampler);
            let coord = if m.dim == MimgDim::Cube {
                // `OpImageQueryLod` takes a non-arrayed `vec3` direction for `Cube` / `CubeArray`.
                let (c, _) = self.mimg_f32_list(&regs, 0, coords, m.a16);
                let (dx, dy, dz, _, _) = self.cube_coord_to_dir_and_slice(c[0], c[1], c[2]);
                self.build_vec(self.ty_f32, &[dx, dy, dz])
            } else {
                let q = m.dim.gradient_count() as usize;
                let (c, _) = self.mimg_f32_list(&regs, 0, q, m.a16);
                self.build_vec(self.ty_f32, &c)
            };
            self.require_cap(CAP_IMAGE_QUERY);
            let lod2 = self.id();
            self.body.push(inst(
                OP_IMAGE_QUERY_LOD,
                &[self.ty_v2f32, lod2, combined, coord],
            ));
            let zero = self.const_f32(0.0);
            let mut comps = Vec::new();
            for k in 0..4u32 {
                if (m.dmask >> k) & 1 != 0 {
                    comps.push(if k < 2 {
                        let f = self.id();
                        self.body
                            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, lod2, k]));
                        f
                    } else {
                        zero
                    });
                }
            }
            for (n, f) in comps.into_iter().enumerate() {
                let bits = self.bitcast_u32(f);
                self.write_vgpr_masked(m.vdata.wrapping_add(n as u8), bits);
            }
            return Ok(());
        }
        if m.op == MimgOp::GetResinfo {
            // (width, height, depth / layers, mip levels) of the sampled view at a mip level.
            if ms == 1 {
                return unsupported();
            }
            let mip = if m.a16 {
                a16_half(self, 0)
            } else {
                self.read_vgpr(regs[0])
            };
            let image_index = self.image_slot_index(m.srsrc, m.dim, false, pc_bytes);
            let images = self.image_array(m.dim, false);
            let image = self.load_descriptor(images, image_index);
            self.require_cap(CAP_IMAGE_QUERY);
            let n = match m.dim {
                MimgDim::D1 => 1,
                MimgDim::D2 | MimgDim::D1Array => 2,
                _ => 3,
            };
            let ty_size = if n == 1 {
                self.ty_u32
            } else {
                self.vec_type(self.ty_u32, n)
            };
            let size = self.id();
            self.body
                .push(inst(OP_IMAGE_QUERY_SIZE_LOD, &[ty_size, size, image, mip]));
            let levels = self.op1(OP_IMAGE_QUERY_LEVELS, self.ty_u32, image);
            let zero = self.const_u32(0);
            let one = self.const_u32(1);
            let mut vals = Vec::new();
            for k in 0..4u32 {
                if (m.dmask >> k) & 1 == 0 {
                    continue;
                }
                vals.push(match k {
                    3 => levels,
                    _ if k < n => {
                        if n == 1 {
                            size
                        } else {
                            let e = self.id();
                            self.body
                                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, size, k]));
                            if k == 2 && m.dim == MimgDim::Cube {
                                // `OpImageQuerySizeLod` on CubeArray reports cube count; RDNA expects face count (6 * cubes).
                                let c6 = self.const_u32(6);
                                self.op2(OP_I_MUL, self.ty_u32, e, c6)
                            } else {
                                e
                            }
                        }
                    }
                    _ if k == 2 => one,
                    _ => zero,
                });
            }
            for (i, v) in vals.into_iter().enumerate() {
                self.write_vgpr_masked(m.vdata.wrapping_add(i as u8), v);
            }
            return Ok(());
        }

        // Integer texel coordinates (plus sample index for MSAA, mip for *_mip).
        let coord_regs = if ms == 1 { coords - 1 } else { coords };
        // Every address component (coordinates, then sample index / mip level).
        let n_comps = coords + usize::from(m.op.has_mip());
        let comps: Vec<u32> = if m.a16 {
            (0..n_comps).map(|k| a16_half(self, k)).collect()
        } else {
            regs[..n_comps.min(regs.len())]
                .iter()
                .map(|&r| self.read_vgpr(r))
                .collect()
        };
        let mut coord_comps: Vec<u32> = comps[..coord_regs].to_vec();
        // Non-sampled cube operations route to `D2Array` (binding 5 / 13) with `layer = (z >> 3) * 6 + (z & 7)`.
        let eff_dim = if m.dim == MimgDim::Cube {
            coord_comps[2] = self.cube_z_to_d2array_layer(coord_comps[2]);
            MimgDim::D2Array
        } else {
            m.dim
        };
        let extra = comps.get(coords).copied();
        match m.op {
            MimgOp::Load | MimgOp::LoadMip | MimgOp::MsaaLoad => {
                let image_index = self.image_slot_index(m.srsrc, eff_dim, false, pc_bytes);
                let images = self.image_array(eff_dim, false);
                let image = self.load_descriptor(images, image_index);
                let coord = self.build_vec(self.ty_u32, &coord_comps);
                let ty_v4f32 = self.vec_type(self.ty_f32, 4);
                let result = self.id();
                let mut ops = vec![ty_v4f32, result, image, coord];
                if ms == 1 {
                    let sample = comps[coords - 1];
                    ops.extend([IMG_OP_SAMPLE, sample]);
                } else {
                    let lod = match (m.op, extra) {
                        (MimgOp::LoadMip, Some(l)) => l,
                        _ => self.const_u32(0),
                    };
                    ops.extend([IMG_OP_LOD, lod]);
                }
                self.body.push(inst(OP_IMAGE_FETCH, &ops));
                self.write_image_result(m, result, false);
            }
            MimgOp::Store => {
                // Read everything before branching on the lane mask.
                let image_index = self.image_slot_index(m.srsrc, eff_dim, true, pc_bytes);
                let zero = self.const_f32(0.0);
                let mut texel = [zero; 4];
                let mut n = 0u8;
                for (k, slot) in texel.iter_mut().enumerate() {
                    if (m.dmask >> k) & 1 != 0 {
                        *slot = if m.d16 {
                            // Two f16 components per VGPR, low half first.
                            let raw = self.read_vgpr(m.vdata.wrapping_add(n / 2));
                            let h = if n % 2 == 0 {
                                raw
                            } else {
                                let c16 = self.const_u32(16);
                                self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
                            };
                            self.f16_to_f32(h)
                        } else {
                            self.vgpr_f32(m.vdata.wrapping_add(n))
                        };
                        n += 1;
                    }
                }
                let lbl_merge = if self.exec_always_active {
                    0
                } else {
                    let active = self.emit_lane_active();
                    let lbl_do = self.id();
                    let lbl_merge = self.id();
                    self.res.clear_bb_cse();
                    self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                    self.body
                        .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_do]));
                    lbl_merge
                };
                let images = self.image_array(eff_dim, true);
                let image = self.load_descriptor(images, image_index);
                let coord = self.build_vec(self.ty_u32, &coord_comps);
                let value = self.build_vec(self.ty_f32, &texel);
                let mut ops = vec![image, coord, value];
                if ms == 1 {
                    ops.extend([IMG_OP_SAMPLE, comps[coords - 1]]);
                }
                self.body.push(inst(OP_IMAGE_WRITE, &ops));
                if lbl_merge != 0 {
                    self.res.clear_bb_cse();
                    self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                    self.body.push(inst(OP_LABEL, &[lbl_merge]));
                }
            }
            _ => return unsupported(),
        }
        Ok(())
    }

    /// `image_atomic_*` on a storage image: 32-bit ops use an `R32ui` view of binding `8 + dim`;
    /// 64-bit ops (`dmask == 0x3`, or `0xF` for `cmpswap`) use an `R64ui` view at
    /// `slot + ATOMIC64_STORAGE_OFFSET` (`VK_EXT_shader_image_atomic_int64`). Device-scope
    /// relaxed atomics, the old value returned to `vdata` when `glc` is set.
    fn emit_image_atomic(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        m: &MimgInst,
    ) -> Result<(), EmitError> {
        use hamlet_rdna::MubufAtomicOp as A;
        let op = match m.op {
            MimgOp::AtomicSwap => A::Swap,
            MimgOp::AtomicCmpswap => A::Cmpswap,
            MimgOp::AtomicAdd => A::Add,
            MimgOp::AtomicSub => A::Sub,
            MimgOp::AtomicSmin => A::Smin,
            MimgOp::AtomicUmin => A::Umin,
            MimgOp::AtomicSmax => A::Smax,
            MimgOp::AtomicUmax => A::Umax,
            MimgOp::AtomicAnd => A::And,
            MimgOp::AtomicOr => A::Or,
            MimgOp::AtomicXor => A::Xor,
            // inc / dec wrap against the data value: not observed, no lowering.
            _ => return Err(unimplemented(pc_bytes, inst_ref)),
        };
        let is_64 = match op {
            A::Cmpswap => m.dmask == 0xF,
            _ => m.dmask == 0x3,
        };
        let regs = m.address_registers();
        let (_, _, ms) = image_shape(m.dim, true);
        let n = m.dim.coord_count() as usize;
        if regs.len() < m.address_dwords() as usize {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        // Read everything before branching on the lane mask.
        let comps: Vec<u32> = (0..n)
            .map(|k| {
                if m.a16 {
                    let raw = self.read_vgpr(regs[k / 2]);
                    if k % 2 == 0 {
                        self.u32_and_const(raw, 0xFFFF)
                    } else {
                        let c16 = self.const_u32(16);
                        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw, c16)
                    }
                } else {
                    self.read_vgpr(regs[k])
                }
            })
            .collect();
        let (mut coord_comps, sample) = if ms == 1 {
            (comps[..n - 1].to_vec(), comps[n - 1])
        } else {
            (comps, self.const_u32(0))
        };
        let eff_dim = if m.dim == MimgDim::Cube {
            coord_comps[2] = self.cube_z_to_d2array_layer(coord_comps[2]);
            MimgDim::D2Array
        } else {
            m.dim
        };
        let coord = self.build_vec(self.ty_u32, &coord_comps);
        let (sem_eq, sem_uneq) = if m.glc {
            (SEM_ACQUIRE_RELEASE_IMAGE, SEM_ACQUIRE_IMAGE)
        } else {
            (SEM_NONE, SEM_NONE)
        };
        if is_64 {
            let lo = self.read_vgpr(m.vdata);
            let hi = self.read_vgpr(m.vdata.wrapping_add(1));
            let data = self.pack_u64(lo, hi);
            let cmp = (op == A::Cmpswap).then(|| {
                let clo = self.read_vgpr(m.vdata.wrapping_add(2));
                let chi = self.read_vgpr(m.vdata.wrapping_add(3));
                self.pack_u64(clo, chi)
            });
            let image_index = self.atomic64_image_slot_index(m.srsrc, eff_dim, pc_bytes);
            let arr = self.atomic64_image_array(eff_dim);
            let lbl_merge = if self.exec_always_active {
                0
            } else {
                let active = self.emit_lane_active();
                let lbl_do = self.id();
                let lbl_merge = self.id();
                self.res.clear_bb_cse();
                self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
                self.body
                    .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_do]));
                lbl_merge
            };
            let img_ptr = self.id();
            self.body.push(inst(
                OP_ACCESS_CHAIN,
                &[arr.ty_ptr_elem, img_ptr, arr.var, image_index],
            ));
            let ty_texel_ptr = self.ptr_type(SC_IMAGE, self.ty_u64);
            let texel = self.id();
            self.body.push(inst(
                OP_IMAGE_TEXEL_POINTER,
                &[ty_texel_ptr, texel, img_ptr, coord, sample],
            ));
            let old = self.atomic_device_u64(op, texel, data, cmp, sem_eq, sem_uneq);
            if m.glc {
                let old_lo = self.u64_lo(old);
                let old_hi = self.u64_hi(old);
                self.set_vgpr(m.vdata, old_lo);
                self.set_vgpr(m.vdata.wrapping_add(1), old_hi);
            }
            if lbl_merge != 0 {
                self.res.clear_bb_cse();
                self.body.push(inst(OP_BRANCH, &[lbl_merge]));
                self.body.push(inst(OP_LABEL, &[lbl_merge]));
            }
            return Ok(());
        }
        let data = self.read_vgpr(m.vdata);
        let cmp = (op == A::Cmpswap).then(|| self.read_vgpr(m.vdata.wrapping_add(1)));
        let image_index = self.image_slot_index(m.srsrc, eff_dim, true, pc_bytes);
        let arr = self.atomic_image_array(eff_dim);
        let lbl_merge = if self.exec_always_active {
            0
        } else {
            let active = self.emit_lane_active();
            let lbl_do = self.id();
            let lbl_merge = self.id();
            self.res.clear_bb_cse();
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_do]));
            lbl_merge
        };
        let img_ptr = self.id();
        self.body.push(inst(
            OP_ACCESS_CHAIN,
            &[arr.ty_ptr_elem, img_ptr, arr.var, image_index],
        ));
        let ty_texel_ptr = self.ptr_type(SC_IMAGE, self.ty_u32);
        let texel = self.id();
        self.body.push(inst(
            OP_IMAGE_TEXEL_POINTER,
            &[ty_texel_ptr, texel, img_ptr, coord, sample],
        ));
        let old = self.atomic_device(op, texel, data, cmp, sem_eq, sem_uneq);
        if m.glc {
            self.set_vgpr(m.vdata, old);
        }
        if lbl_merge != 0 {
            self.res.clear_bb_cse();
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
        }
        Ok(())
    }

    /// Range-checked storage slot shifted into the `R64_UINT` twin half (`2048..4096`).
    fn atomic64_image_slot_index(&mut self, srsrc: u8, dim: MimgDim, pc_bytes: u32) -> u32 {
        let index = self.read_sgpr(srsrc);
        if self.ssa_active
            && self.fast_codegen
            && !self.emit_diag
            && let Some(&slot) = self.res.bb_image_slot.get(&(index, 2))
        {
            return slot;
        }
        let half = self.const_u32(ATOMIC64_STORAGE_OFFSET);
        let in_range = self.op2(OP_U_LESS_THAN, self.ty_bool, index, half);
        let binding = dim.to_bits() + 8;
        self.report_image_oob(in_range, index, binding, pc_bytes);
        let zero = self.const_u32(0);
        let base = self.select(self.ty_u32, in_range, index, zero);
        let slot = self.op2(OP_I_ADD, self.ty_u32, base, half);
        let slot = self.subgroup_broadcast_first_u32(slot);
        if self.ssa_active && self.fast_codegen && !self.emit_diag {
            self.res.bb_image_slot.insert((index, 2), slot);
        }
        slot
    }

    /// Runtime array of `R64ui` storage images of `dim`, aliasing the storage-image binding
    /// `8 + dim` (`VK_EXT_shader_image_atomic_int64` / `SPV_EXT_shader_image_int64`).
    fn atomic64_image_array(&mut self, dim: MimgDim) -> ImageArray {
        if let Some((_, arr)) = self.res.atomic64_images.iter().find(|(d, _)| *d == dim) {
            return *arr;
        }
        let (spv_dim, arrayed, ms) = image_shape(dim, true);
        self.require_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        self.require_cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
        self.require_cap(CAP_INT64);
        self.require_cap(CAP_INT64_ATOMICS);
        self.require_cap(CAP_INT64_IMAGE_EXT);
        self.require_ext("SPV_EXT_shader_image_int64");
        if spv_dim == DIM_1D {
            self.require_cap(CAP_IMAGE_1D);
        }
        if ms == 1 {
            self.require_cap(CAP_STORAGE_IMAGE_MULTISAMPLE);
        }
        let shared = self
            .res
            .atomic64_images
            .iter()
            .find(|(d, _)| image_shape(*d, true) == (spv_dim, arrayed, ms))
            .map(|(_, a)| a.ty_image);
        let ty_image = match shared {
            Some(t) => t,
            None => {
                let t = self.id();
                self.types_consts.push(inst(
                    OP_TYPE_IMAGE,
                    &[t, self.ty_u64, spv_dim, 0, arrayed, ms, 2, IMAGE_FORMAT_R64UI],
                ));
                t
            }
        };
        let binding = ResourceBinding {
            set: RESOURCE_DESCRIPTOR_SET,
            binding: dim.to_bits() + 8,
            kind: ResourceKind::StorageImage,
            dim: Some(dim),
        };
        let arr = self.descriptor_array(ty_image, binding.binding);
        self.res.atomic64_images.push((dim, arr));
        if !self.res.images.iter().any(|(b, _)| *b == binding)
            && !self.res.extra_bindings.contains(&binding)
        {
            self.res.extra_bindings.push(binding);
        }
        arr
    }

    /// Runtime array of `R32ui` storage images of `dim`, aliasing the storage-image
    /// binding `8 + dim` (same descriptor type, a format-qualified view for atomics).
    fn atomic_image_array(&mut self, dim: MimgDim) -> ImageArray {
        if let Some((_, arr)) = self.res.atomic_images.iter().find(|(d, _)| *d == dim) {
            return *arr;
        }
        let (spv_dim, arrayed, ms) = image_shape(dim, true);
        self.require_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        self.require_cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
        if spv_dim == DIM_1D {
            self.require_cap(CAP_IMAGE_1D);
        }
        if ms == 1 {
            self.require_cap(CAP_STORAGE_IMAGE_MULTISAMPLE);
        }
        let shared = self
            .res
            .atomic_images
            .iter()
            .find(|(d, _)| image_shape(*d, true) == (spv_dim, arrayed, ms))
            .map(|(_, a)| a.ty_image);
        let ty_image = match shared {
            Some(t) => t,
            None => {
                let t = self.id();
                self.types_consts.push(inst(
                    OP_TYPE_IMAGE,
                    &[t, self.ty_u32, spv_dim, 0, arrayed, ms, 2, IMAGE_FORMAT_R32UI],
                ));
                t
            }
        };
        let binding = ResourceBinding {
            set: RESOURCE_DESCRIPTOR_SET,
            binding: dim.to_bits() + 8,
            kind: ResourceKind::StorageImage,
            dim: Some(dim),
        };
        let arr = self.descriptor_array(ty_image, binding.binding);
        self.res.atomic_images.push((dim, arr));
        if !self.res.images.iter().any(|(b, _)| *b == binding)
            && !self.res.extra_bindings.contains(&binding)
        {
            self.res.extra_bindings.push(binding);
        }
        arr
    }

    /// Write the `dmask`-selected components of an image result into consecutive VGPRs.
    fn write_image_result(&mut self, m: &MimgInst, result: u32, scalar: bool) {
        let comps: Vec<u32> = if scalar {
            // Depth-compare result: a single value in the first data register.
            vec![result]
        } else {
            (0..4u32)
                .filter(|k| (m.dmask >> k) & 1 != 0)
                .map(|k| {
                    let f = self.id();
                    self.body
                        .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, result, k]));
                    f
                })
                .collect()
        };
        if m.d16 {
            // Two f16 results per VGPR, low half first.
            for (n, pair) in comps.chunks(2).enumerate() {
                let lo = self.f32_to_f16(pair[0]);
                let packed = match pair.get(1) {
                    Some(&f) => {
                        let hi = self.f32_to_f16(f);
                        self.bfi(lo, hi, 16, 16)
                    }
                    None => lo,
                };
                self.write_vgpr_masked(m.vdata.wrapping_add(n as u8), packed);
            }
            return;
        }
        for (n, f) in comps.into_iter().enumerate() {
            self.write_vgpr_f32_masked(m.vdata.wrapping_add(n as u8), f);
        }
    }
}
