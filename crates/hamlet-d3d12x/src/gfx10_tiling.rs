//! GFX10 non-XOR swizzle addressing (`SW_4KB_S` / `SW_64KB_S` / `SW_64KB_D`, the
//! `XG_TEXTURE_LAYOUT` values `0x105` / `0x109` / `0x10A`) and the per-slice surface layout of
//! 2D textures in those modes.
//!
//! Source: the bit-position tables and layout rules of `reports/m6_detile_and_bcpack_spec.md`
//! (sections 2.1-2.4), which were derived from the public AMD addrlib pattern tables. For
//! non-XOR modes every address bit `i >= log2(bpe)` is one element-coordinate bit, so the
//! in-block offset is OR-separable: `offset = TX[x] | TY[y]`. No pipe, bank or packer bits are
//! involved, so the result does not depend on the GPU's address configuration.
//!
//! Layout of one array slice (elements = texels, or 4x4 blocks for BC formats):
//! `[tail block][mip first_tail-1] ... [mip 0]`, each non-tail mip a row-major grid of whole
//! 64 KiB blocks; the tail block holds every mip `>= first_tail` at fixed element origins.

/// Swizzle modes Hamlet detiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwMode {
    /// `SW_4KB_S` (`0x105`).
    S4KS,
    /// `SW_64KB_S` (`0x109`).
    S64KS,
    /// `SW_64KB_D` (`0x10A`).
    S64KD,
}

impl SwMode {
    pub fn from_layout(layout: u32) -> Option<Self> {
        match layout {
            0x105 => Some(Self::S4KS),
            0x109 => Some(Self::S64KS),
            0x10A => Some(Self::S64KD),
            _ => None,
        }
    }

    /// Mips a tail block can hold (`GetMaxNumMipsInTail`): 8 for 4 KiB, 12 for 64 KiB.
    pub fn max_tail_mips(self) -> u32 {
        if self == Self::S4KS { 8 } else { MAX_TAIL_MIPS }
    }
}

/// Address bits 0..15 of a 64 KiB block per bytes-per-element (1, 2, 4, 8, 16): `b` = byte
/// within the element, `xN` / `yN` = element coordinate bit `N`.
const D64K_RBPLUS: [&str; 5] = [
    "x0 x1 x2 y1 y0 y2 x3 y3 y4 x4 y5 x5 y6 x6 y7 x7",
    "b x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7",
    "b b x0 x1 y0 y1 x2 y2 y3 x3 y4 x4 y5 x5 y6 x6",
    "b b b x0 y0 x1 x2 y1 y2 x3 y3 x4 y4 x5 y5 x6",
    "b b b b x0 y0 x1 y1 y2 x2 y3 x3 y4 x4 y5 x5",
];
/// The legacy (non-RB+) `_D` table differs only at 4 bytes per element (bits 6 and 7 swapped).
const D64K_LEGACY_4B: &str = "b b x0 x1 y0 y1 y2 x2 y3 x3 y4 x4 y5 x5 y6 x6";
const S4K: [&str; 5] = [
    "x0 x1 x2 x3 y0 y1 y2 y3 y4 x4 y5 x5",
    "b x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5",
    "b b x0 x1 y0 y1 y2 x2 y3 x3 y4 x4",
    "b b b x0 y0 y1 x1 x2 y2 x3 y3 x4",
    "b b b b y0 y1 x0 x1 y2 x2 y3 x3",
];
const S64K: [&str; 5] = [
    "x0 x1 x2 x3 y0 y1 y2 y3 y4 x4 y5 x5 y6 x6 y7 x7",
    "b x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7",
    "b b x0 x1 y0 y1 y2 x2 y3 x3 y4 x4 y5 x5 y6 x6",
    "b b b x0 y0 y1 x1 x2 y2 x3 y3 x4 y4 x5 y5 x6",
    "b b b b y0 y1 x0 x1 y2 x2 y3 x3 y4 x4 y5 x5",
];

/// Block size in bytes (64 KiB).
pub const BLOCK_BYTES: u64 = 1 << 16;
/// Most mips a 64 KiB tail block can hold.
pub const MAX_TAIL_MIPS: u32 = 12;

/// One in-block equation as two OR lookup tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Equation {
    /// Block size, log2 bytes (12 or 16).
    pub block_log2: u32,
    /// Mips the tail block holds at most.
    pub max_tail: u32,
    pub log2bpe: u32,
    /// Block width / height in elements, log2.
    pub bw_log2: u32,
    pub bh_log2: u32,
    /// `tx[x]` for `x < bw`, `ty[y]` for `y < bh`: byte offset contributions.
    pub tx: Vec<u32>,
    pub ty: Vec<u32>,
}

impl Equation {
    pub fn bpe(&self) -> u32 {
        1 << self.log2bpe
    }

    pub fn bw(&self) -> u32 {
        1 << self.bw_log2
    }

    pub fn bh(&self) -> u32 {
        1 << self.bh_log2
    }

    pub fn block_bytes(&self) -> u64 {
        1 << self.block_log2
    }

    /// In-block byte offset of element `(x, y)` (`x < bw`, `y < bh`).
    #[inline]
    pub fn offset(&self, x: u32, y: u32) -> u32 {
        self.tx[x as usize] | self.ty[y as usize]
    }
}

fn parse_equation(spec: &str, log2bpe: u32, max_tail: u32) -> Equation {
    let toks: Vec<&str> = spec.split_whitespace().collect();
    assert!(toks.len() == 16 || toks.len() == 12, "a 4 KiB / 64 KiB equation has 12 / 16 address bits");
    let mut xbits = Vec::new();
    let mut ybits = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let (c, n) = t.split_at(1);
        match c {
            "b" => {}
            "x" => xbits.push((n.parse::<u32>().unwrap(), i as u32)),
            "y" => ybits.push((n.parse::<u32>().unwrap(), i as u32)),
            _ => unreachable!("bad equation token {t}"),
        }
    }
    let lut = |bits: &[(u32, u32)]| -> Vec<u32> {
        let n = 1u32 << bits.len();
        (0..n).map(|v| bits.iter().fold(0u32, |a, &(cb, ab)| a | (((v >> cb) & 1) << ab))).collect()
    };
    Equation { block_log2: toks.len() as u32, max_tail, log2bpe, bw_log2: xbits.len() as u32, bh_log2: ybits.len() as u32, tx: lut(&xbits), ty: lut(&ybits) }
}

/// The equation of `mode` at `bpe` bytes per element (1, 2, 4, 8 or 16). `rbplus` selects the
/// RB+ table (every gfx10.3 part); it only matters for `_D` at 4 bytes.
pub fn equation(mode: SwMode, bpe: u32, rbplus: bool) -> Option<Equation> {
    let log2bpe = match bpe {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        _ => return None,
    };
    let spec = match mode {
        SwMode::S64KD if log2bpe == 2 && !rbplus => D64K_LEGACY_4B,
        SwMode::S64KD => D64K_RBPLUS[log2bpe as usize],
        SwMode::S64KS => S64K[log2bpe as usize],
        SwMode::S4KS => S4K[log2bpe as usize],
    };
    Some(parse_equation(spec, log2bpe, mode.max_tail_mips()))
}

/// Where one mip of a slice sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipPlace {
    /// Byte offset from the slice start.
    pub offset: u64,
    /// Extent in elements.
    pub w: u32,
    pub h: u32,
    /// Grid of 64 KiB blocks (`0 x 0` for a tail mip).
    pub pitch_blocks: u32,
    pub height_blocks: u32,
    /// Element origin inside the tail block (`None` outside the tail).
    pub tail: Option<(u32, u32)>,
}

/// GFX10 layout of one slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceLayout {
    pub slice_bytes: u64,
    /// First mip in the tail block (`mips` when there is no tail).
    pub first_tail: u32,
    pub mips: Vec<MipPlace>,
}

/// 256-byte micro-block dims per log2(bpe) (tail mip origins are multiples of these).
const B256: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];

fn compact_bits(v: u32, odd: bool) -> u32 {
    let mut out = 0;
    let mut k = 0;
    let mut i = u32::from(odd);
    while i < 32 {
        out |= ((v >> i) & 1) << k;
        k += 1;
        i += 2;
    }
    out
}

/// Element origin `(x, y)` of tail slot byte offset `mo` (a multiple of 256).
pub fn tail_origin(log2bpe: u32, mo: u32) -> (u32, u32) {
    let (bw, bh) = B256[log2bpe as usize];
    let s = mo >> 8;
    (compact_bits(s, true) * bw, compact_bits(s, false) * bh)
}

/// Byte offset of tail slot `m` (0 = smallest mip, `max_tail - 1` = the first tail mip).
fn tail_slot_offset(m: u32) -> u32 {
    if m > 6 { 16 << m } else { m << 8 }
}

/// Layout of a 2D slice of `w_el x h_el` elements (mip 0) with `mips` mips.
pub fn layout_2d(eq: &Equation, w_el: u32, h_el: u32, mips: u32) -> SliceLayout {
    let mips = mips.max(1);
    let (bw, bh) = (eq.bw(), eq.bh());
    let dims: Vec<(u32, u32)> =
        (0..mips).map(|i| ((w_el.max(1)).div_ceil(1 << i).max(1), (h_el.max(1)).div_ceil(1 << i).max(1))).collect();
    let first_tail = if mips > 1 {
        (0..mips).find(|&i| dims[i as usize].0 <= bw / 2 && dims[i as usize].1 <= bh && mips - i <= eq.max_tail).unwrap_or(mips)
    } else {
        mips
    };
    let has_tail = first_tail < mips;
    let block = eq.block_bytes();
    let mut places = vec![MipPlace { offset: 0, w: 0, h: 0, pitch_blocks: 0, height_blocks: 0, tail: None }; mips as usize];
    // Smallest mips first: tail block, then mip first_tail-1, ..., mip 0.
    let mut off = if has_tail { block } else { 0 };
    for i in (0..first_tail).rev() {
        let (w, h) = dims[i as usize];
        let (pb, hb) = (w.div_ceil(bw), h.div_ceil(bh));
        places[i as usize] = MipPlace { offset: off, w, h, pitch_blocks: pb, height_blocks: hb, tail: None };
        off += pb as u64 * hb as u64 * block;
    }
    for i in first_tail..mips {
        let (w, h) = dims[i as usize];
        let slot = eq.max_tail - 1 - (i - first_tail);
        places[i as usize] =
            MipPlace { offset: 0, w, h, pitch_blocks: 0, height_blocks: 0, tail: Some(tail_origin(eq.log2bpe, tail_slot_offset(slot))) };
    }
    SliceLayout { slice_bytes: off, first_tail, mips: places }
}

/// Byte offset of element `(x, y)` of mip `p`, relative to the start of the region the mip
/// was placed in (`p.offset` is *not* added: callers pass the region base).
#[inline]
pub fn element_offset(eq: &Equation, p: &MipPlace, x: u32, y: u32) -> u64 {
    match p.tail {
        Some((tx, ty)) => eq.offset(x + tx, y + ty) as u64,
        None => {
            let blk = (y >> eq.bh_log2) as u64 * p.pitch_blocks as u64 + (x >> eq.bw_log2) as u64;
            (blk << eq.block_log2) + eq.offset(x & (eq.bw() - 1), y & (eq.bh() - 1)) as u64
        }
    }
}

/// Bytes the region of mip `p` spans from its base (whole blocks of `eq`).
pub fn region_bytes_of(eq: &Equation, p: &MipPlace) -> u64 {
    let b = eq.block_bytes();
    if p.tail.is_some() { b } else { p.pitch_blocks as u64 * p.height_blocks as u64 * b }
}

/// [`region_bytes_of`] for 64 KiB blocks.
pub fn region_bytes(p: &MipPlace) -> u64 {
    if p.tail.is_some() { BLOCK_BYTES } else { p.pitch_blocks as u64 * p.height_blocks as u64 * BLOCK_BYTES }
}

/// Detile mip `p` from `src` (its region starts at `src[0]`) into tight rows appended to `out`
/// (`p.w * bpe` bytes per row, `p.h` rows). `None` when `src` is too short.
pub fn detile_mip(src: &[u8], eq: &Equation, p: &MipPlace, out: &mut Vec<u8>) -> Option<()> {
    if (src.len() as u64) < region_bytes_of(eq, p) {
        return None;
    }
    let bpe = eq.bpe() as usize;
    out.reserve(p.w as usize * p.h as usize * bpe);
    for y in 0..p.h {
        for x in 0..p.w {
            let a = element_offset(eq, p, x, y) as usize;
            out.extend_from_slice(&src[a..a + bpe]);
        }
    }
    Some(())
}

/// Inverse of [`detile_mip`]: write tight rows `src` into the tiled region `dst`.
pub fn tile_mip(src: &[u8], eq: &Equation, p: &MipPlace, dst: &mut [u8]) -> Option<()> {
    let bpe = eq.bpe() as usize;
    if src.len() < p.w as usize * p.h as usize * bpe || (dst.len() as u64) < region_bytes_of(eq, p) {
        return None;
    }
    let mut i = 0;
    for y in 0..p.h {
        for x in 0..p.w {
            let a = element_offset(eq, p, x, y) as usize;
            dst[a..a + bpe].copy_from_slice(&src[i..i + bpe]);
            i += bpe;
        }
    }
    Some(())
}

/// `(bytes per element, block dim)` -> element extent of a `w x h` pixel mip 0.
pub fn element_extent(width: u64, height: u32, block: u32) -> (u32, u32) {
    let b = block.max(1) as u64;
    ((width.div_ceil(b)).min(u32::MAX as u64) as u32, height.div_ceil(block.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eqd(bpe: u32) -> Equation {
        equation(SwMode::S64KD, bpe, true).unwrap()
    }

    #[test]
    fn block_dims() {
        for (bpe, bw, bh) in [(1, 256, 256), (2, 256, 128), (4, 128, 128), (8, 128, 64), (16, 64, 64)] {
            for mode in [SwMode::S64KD, SwMode::S64KS] {
                let e = equation(mode, bpe, true).unwrap();
                assert_eq!((e.bw(), e.bh()), (bw, bh), "{mode:?} {bpe}");
            }
        }
        assert!(equation(SwMode::S64KD, 3, true).is_none());
    }

    #[test]
    fn in_block_goldens() {
        let check = |e: &Equation, v: &[((u32, u32), u32)]| {
            for &((x, y), want) in v {
                assert_eq!(e.offset(x, y), want, "({x},{y}) bpe {}", e.bpe());
            }
        };
        check(&eqd(16), &[((1, 0), 0x10), ((0, 1), 0x20), ((3, 5), 0x170), ((7, 3), 0x2f0), ((13, 2), 0xa90), ((31, 17), 0x3a70), ((63, 63), 0xfff0)]);
        check(&eqd(8), &[((1, 0), 0x8), ((0, 1), 0x10), ((3, 5), 0x138), ((7, 3), 0xf8), ((13, 2), 0x2c8), ((31, 17), 0x1a78), ((127, 63), 0xfff8)]);
        check(&eqd(4), &[((3, 5), 0x9c), ((7, 3), 0x7c), ((13, 2), 0x264), ((31, 17), 0xe5c)]);
        let legacy = equation(SwMode::S64KD, 4, false).unwrap();
        check(&legacy, &[((3, 5), 0x5c), ((7, 3), 0xbc), ((13, 2), 0x2a4), ((31, 17), 0xe9c)]);
        check(&eqd(1), &[((3, 5), 0x33), ((7, 3), 0x1f), ((13, 2), 0x4d), ((31, 17), 0x357), ((255, 255), 0xffff)]);
        let s16 = equation(SwMode::S64KS, 16, true).unwrap();
        check(&s16, &[((1, 0), 0x40), ((0, 1), 0x10), ((3, 5), 0x1d0), ((13, 2), 0xa60), ((31, 17), 0x3ad0)]);
        let k8 = equation(SwMode::S4KS, 8, true).unwrap();
        assert_eq!((k8.bw(), k8.bh(), k8.block_bytes()), (32, 16, 4096));
        check(&k8, &[((3, 5), 0x158), ((13, 2), 0x2a8)]);
    }

    #[test]
    fn four_kib_surface_layout() {
        // BC1 128x1024, 6 mips at 0x105: 32x256 elements, 32x16 blocks of 4 KiB.
        let e = equation(SwMode::S4KS, 8, true).unwrap();
        let l = layout_2d(&e, 32, 256, 6);
        // mip0 1x16, mip1 1x8, mip2 1x4, mip3 1x2 blocks; mips 4-5 in the tail (w <= 16, h <= 16).
        assert_eq!(l.first_tail, 4);
        assert_eq!(l.slice_bytes, 4096 * (1 + 2 + 4 + 8 + 16));
        assert_eq!(l.mips[3].offset, 4096);
        assert_eq!(l.mips[0].offset, 4096 * 15);
        // The first tail mip sits at slot 7 (0x800), the next at slot 6 (0x600).
        assert_eq!(e.offset(l.mips[4].tail.unwrap().0, l.mips[4].tail.unwrap().1), 0x800);
        assert_eq!(e.offset(l.mips[5].tail.unwrap().0, l.mips[5].tail.unwrap().1), 0x600);
    }

    #[test]
    fn equations_are_bijections() {
        for mode in [SwMode::S64KD, SwMode::S64KS, SwMode::S4KS] {
            for bpe in [1u32, 2, 4, 8, 16] {
                for rbplus in [true, false] {
                    let e = equation(mode, bpe, rbplus).unwrap();
                    let mut seen = vec![false; e.block_bytes() as usize / bpe as usize];
                    for y in 0..e.bh() {
                        for x in 0..e.bw() {
                            let o = e.offset(x, y);
                            assert_eq!(o % bpe, 0);
                            let k = (o / bpe) as usize;
                            assert!(!seen[k], "{mode:?} {bpe} collision at ({x},{y})");
                            seen[k] = true;
                        }
                    }
                    assert!(seen.iter().all(|&s| s));
                }
            }
        }
    }

    #[test]
    fn tail_slots_match_their_offsets() {
        for bpe in [1u32, 2, 4, 8, 16] {
            let e = eqd(bpe);
            for m in 0..MAX_TAIL_MIPS {
                let mo = tail_slot_offset(m);
                let (tx, ty) = tail_origin(e.log2bpe, mo);
                assert_eq!(e.offset(tx, ty), mo, "bpe {bpe} slot {m}");
            }
        }
        // Spec table, 16 B row.
        let want = [(0x8000, (32, 0)), (0x4000, (0, 32)), (0x600, (4, 8)), (0x500, (0, 12)), (0x100, (0, 4))];
        for (mo, xy) in want {
            assert_eq!(tail_origin(4, mo), xy);
        }
    }

    /// Slice-relative byte address of `(mip, x, y)` (GFX10 order).
    fn addr(l: &SliceLayout, e: &Equation, mip: u32, x: u32, y: u32) -> u64 {
        let p = &l.mips[mip as usize];
        p.offset + element_offset(e, p, x, y)
    }

    #[test]
    fn surface_goldens() {
        // BC7 512x512 x32, 10 mips.
        let e = eqd(16);
        let l = layout_2d(&e, 128, 128, 10);
        assert_eq!((l.slice_bytes, l.first_tail), (0x60000, 2));
        assert_eq!((l.mips[0].offset, l.mips[0].pitch_blocks, l.mips[0].height_blocks), (0x20000, 2, 2));
        assert_eq!(l.mips[1].offset, 0x10000);
        let tails: Vec<_> = (2..10).map(|m| l.mips[m].tail.unwrap()).collect();
        assert_eq!(tails, [(32, 0), (0, 32), (16, 0), (0, 16), (8, 0), (4, 8), (0, 12), (0, 8)]);
        assert_eq!(addr(&l, &e, 0, 5, 9), 0x20630);
        assert_eq!(addr(&l, &e, 0, 127, 127), 0x5fff0);
        assert_eq!(addr(&l, &e, 1, 3, 2), 0x100d0);
        assert_eq!(addr(&l, &e, 9, 0, 0), 0x400);
        // BC1 256x256 x64, 9 mips: the whole chain in the tail.
        let e8 = eqd(8);
        let l = layout_2d(&e8, 64, 64, 9);
        assert_eq!((l.slice_bytes, l.first_tail, l.mips[0].tail), (0x10000, 0, Some((64, 0))));
        assert_eq!(addr(&l, &e8, 0, 5, 9), 0x8458);
        assert_eq!(addr(&l, &e8, 1, 3, 2), 0x40a8);
        assert_eq!(addr(&l, &e8, 8, 0, 0), 0x300);
        // BC5 256x256, 9 mips.
        let l = layout_2d(&e, 64, 64, 9);
        assert_eq!((l.slice_bytes, l.mips[0].offset), (0x20000, 0x10000));
        assert_eq!(addr(&l, &e, 0, 5, 9), 0x10630);
        assert_eq!(addr(&l, &e, 1, 3, 2), 0x80d0);
        // BC7 1024x1024, 9 mips.
        let l = layout_2d(&e, 256, 256, 9);
        assert_eq!(l.slice_bytes, 0x160000);
        assert_eq!((l.mips[0].offset, l.mips[1].offset, l.mips[2].offset), (0x60000, 0x20000, 0x10000));
        assert_eq!(addr(&l, &e, 0, 255, 255), 0x15fff0);
        // BC7 2048x1024, 9 mips.
        let l = layout_2d(&e, 512, 256, 9);
        assert_eq!((l.slice_bytes, l.first_tail, l.mips[3].offset), (0x2c0000, 4, 0x10000));
        assert_eq!(addr(&l, &e, 0, 511, 255), 0x2bfff0);
        // BC7 2048x64, 1 mip.
        let l = layout_2d(&e, 512, 16, 1);
        assert_eq!((l.slice_bytes, l.mips[0].pitch_blocks, l.mips[0].height_blocks), (0x80000, 8, 1));
        assert_eq!(addr(&l, &e, 0, 511, 15), 0x7aff0);
        // RGBA8 256x256, 7 mips (RB+).
        let e4 = eqd(4);
        let l = layout_2d(&e4, 256, 256, 7);
        assert_eq!(l.slice_bytes, 0x60000);
        assert_eq!(addr(&l, &e4, 0, 5, 9), 0x20154);
    }

    #[test]
    fn detile_round_trips() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        for mode in [SwMode::S64KD, SwMode::S64KS, SwMode::S4KS] {
            for (bpe, w, h, mips) in [(16u32, 128u32, 128u32, 10u32), (8, 64, 64, 9), (16, 512, 16, 1), (4, 256, 256, 7), (1, 300, 70, 3)] {
                let e = equation(mode, bpe, true).unwrap();
                let l = layout_2d(&e, w, h, mips);
                let tiled: Vec<u8> = (0..l.slice_bytes).map(|_| rnd()).collect();
                for p in &l.mips {
                    let region = &tiled[p.offset as usize..];
                    let mut lin = Vec::new();
                    detile_mip(region, &e, p, &mut lin).unwrap();
                    assert_eq!(lin.len(), (p.w * p.h * bpe) as usize);
                    let mut back = region[..region_bytes_of(&e, p) as usize].to_vec();
                    back.iter_mut().for_each(|b| *b = !*b);
                    tile_mip(&lin, &e, p, &mut back).unwrap();
                    // Every element the mip owns is restored.
                    for y in 0..p.h {
                        for x in 0..p.w {
                            let a = element_offset(&e, p, x, y) as usize;
                            assert_eq!(back[a..a + bpe as usize], region[a..a + bpe as usize]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tail_mips_do_not_overlap() {
        for bpe in [1u32, 2, 4, 8, 16] {
            let e = eqd(bpe);
            let l = layout_2d(&e, 64, 64, 9);
            let mut owner = vec![u8::MAX; 1 << 16];
            for (i, p) in l.mips.iter().enumerate().filter(|(_, p)| p.tail.is_some()) {
                for y in 0..p.h {
                    for x in 0..p.w {
                        let a = element_offset(&e, p, x, y) as usize;
                        assert_eq!(owner[a], u8::MAX, "bpe {bpe} mip {i} overlaps mip {}", owner[a]);
                        owner[a] = i as u8;
                    }
                }
            }
        }
    }
}
