//! Sampled 3D textures whose texels live in title memory (m6 p3j): colour-grading / tonemap
//! LUTs (`17 x 17 x 17 RGBA16F`, 4 KiB-swizzled `0x105`) and small linear ones. Before, all
//! of them (137 SRVs per run) read the white `1 x 1 x 1` default.
//!
//! Each texture gets a frontend sampled index and a presenter volume image
//! ([`hamlet_vk::VolumeDesc`] with no storage slot). Its texels are read from title memory,
//! rearranged into tightly packed `x, y, z` order ([`volume_linear`]) and uploaded when their
//! content hash changes (checked on registration and then every [`RECHECK_PRESENTS`]).

use crate::com::ResourceDesc;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Presents between content checks of one volume texture.
pub const RECHECK_PRESENTS: u64 = 60;
/// Largest volume texture read from title memory.
pub const MAX_VOLUME_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone)]
struct Tracked {
    ptr: u64,
    len: u64,
    desc: ResourceDesc,
    hash: Option<u64>,
    next_check: u64,
    /// Read once for `HAMLET_DUMP_3D` already.
    dumped: bool,
}

#[derive(Default)]
pub struct VolumeSources {
    by_key: Mutex<HashMap<u64, Tracked>>,
    pub uploads: AtomicU64,
    pub unreadable: AtomicU64,
    pub unplaced: AtomicU64,
}

impl VolumeSources {
    /// Track `key` (re-registration with another shape or address checks it again at once).
    pub fn track(&self, key: u64, ptr: u64, len: u64, desc: &ResourceDesc) {
        let mut m = self.by_key.lock().unwrap();
        let same = m.get(&key).is_some_and(|t| t.ptr == ptr && t.len == len && t.desc.format == desc.format && t.desc.width == desc.width && t.desc.layout == desc.layout);
        if !same {
            m.insert(key, Tracked { ptr, len, desc: *desc, hash: None, next_check: 0, dumped: false });
        }
    }

    pub fn len(&self) -> usize {
        self.by_key.lock().unwrap().len()
    }

    /// The upload of `key` did not happen (its image was not registered yet): check it again
    /// at the next present.
    pub fn retry(&self, key: u64) {
        if let Some(t) = self.by_key.lock().unwrap().get_mut(&key) {
            t.hash = None;
            t.next_check = 0;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Volumes due at present `now` whose packed texels changed: `(key, texels)`. `read`
    /// returns the bytes of `(ptr, len)` (title memory, or the pool pages mapped there).
    pub fn due(&self, now: u64, read: impl Fn(u64, u64) -> Option<Vec<u8>>) -> Vec<(u64, Vec<u8>)> {
        let work: Vec<(u64, Tracked)> = {
            let m = self.by_key.lock().unwrap();
            m.iter().filter(|(_, t)| t.next_check <= now).map(|(k, t)| (*k, t.clone())).collect()
        };
        let mut out = Vec::new();
        let mut updates = Vec::with_capacity(work.len());
        for (key, t) in work {
            let Some(raw) = read(t.ptr, t.len) else {
                self.unreadable.fetch_add(1, Ordering::Relaxed);
                updates.push((key, None, false));
                continue;
            };
            let dumped = t.dumped || dump(key, &raw, &t.desc);
            let Some(texels) = volume_linear(&raw, &t.desc) else {
                self.unplaced.fetch_add(1, Ordering::Relaxed);
                updates.push((key, None, dumped));
                continue;
            };
            let h = crate::gpu::fnv1a64(&texels);
            if t.hash != Some(h) {
                out.push((key, texels));
                self.uploads.fetch_add(1, Ordering::Relaxed);
            }
            updates.push((key, Some(h), dumped));
        }
        let mut m = self.by_key.lock().unwrap();
        for (key, h, dumped) in updates {
            if let Some(t) = m.get_mut(&key) {
                if h.is_some() {
                    t.hash = h;
                }
                t.dumped |= dumped;
                t.next_check = now + RECHECK_PRESENTS;
            }
        }
        out
    }
}

/// Bytes per texel of the uncompressed formats volume images take (`None`: not supported).
pub fn texel_bytes(dxgi: u32) -> Option<u32> {
    let t = hamlet_vk::textures::dxgi_texel_format(dxgi)?;
    (t.block == 1).then_some(t.block_bytes)
}

/// Mip 0 of a 3D texture as tightly packed `x`, then `y`, then `z` texels.
///
/// * Linear (`XG` layout `0x100`): Hamlet's own footprint (row pitch from
///   [`crate::resource::copyable_footprints`], slices `rows * pitch` apart).
/// * 4 KiB swizzled (`0x105`): see [`swizzled_4k_offset`].
pub fn volume_linear(raw: &[u8], d: &ResourceDesc) -> Option<Vec<u8>> {
    let bpp = texel_bytes(d.format)? as usize;
    let (w, h, depth) = (d.width as usize, d.height as usize, (d.depth_or_array_size as usize).max(1));
    let mut out = vec![0u8; w * h * depth * bpp];
    match d.layout {
        0x100 | 0 => {
            let (fps, _) = crate::resource::copyable_footprints(d, 0, 1, 0);
            let (placed, info) = fps.first()?;
            let pitch = placed.footprint.row_pitch as usize;
            let rows = (info.num_rows as usize).max(1);
            for z in 0..depth {
                for y in 0..h {
                    let src = placed.offset as usize + (z * rows + y) * pitch;
                    let dst = (z * h + y) * w * bpp;
                    out[dst..dst + w * bpp].copy_from_slice(raw.get(src..src + w * bpp)?);
                }
            }
        }
        0x105 => {
            let (bw, bh, bd) = swizzled_4k_block_dims(bpp)?;
            let mip0_off = swizzled_4k_mip0_block_offset(d, bw, bh, bd);
            let bx = w.div_ceil(bw);
            let by = h.div_ceil(bh);
            let bz = depth.div_ceil(bd);
            let base_blocks = if (mip0_off + bx * by * bz) * 4096 <= raw.len() { mip0_off } else { 0 };
            let base_bytes = base_blocks * 4096;
            for z in 0..depth {
                for y in 0..h {
                    for x in 0..w {
                        let src = base_bytes + swizzled_4k_offset(d, bpp, x, y, z)?;
                        let dst = ((z * h + y) * w + x) * bpp;
                        out[dst..dst + bpp].copy_from_slice(raw.get(src..src + bpp)?);
                    }
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Micro-tile `(width, height, depth)` in texels of one 4 KiB block in GFX10 `SW_4KB_S` 3D
/// (`XG_TEXTURE_LAYOUT` `0x105`) for uncompressed texels of `bpp` bytes.
pub fn swizzled_4k_block_dims(bpp: usize) -> Option<(usize, usize, usize)> {
    match bpp {
        1 => Some((16, 16, 16)),
        2 => Some((8, 16, 16)),
        4 => Some((8, 16, 8)),
        8 => Some((8, 8, 8)),
        16 => Some((4, 8, 8)),
        _ => None,
    }
}

/// 4 KiB block offset of mip 0 inside a GFX10 tail-first `SW_4KB_S` 3D surface (`mips > 1`
/// places the packed tail block first, then smaller non-tail mips, then mip 0).
pub fn swizzled_4k_mip0_block_offset(d: &ResourceDesc, bw: usize, bh: usize, bd: usize) -> usize {
    let mips = crate::resource::mip_count(d);
    if mips <= 1 {
        return 0;
    }
    let (mut blocks, mut has_tail) = (0usize, false);
    for m in 1..mips {
        let mw = ((d.width >> m).max(1)) as usize;
        let mh = (d.height >> m).max(1) as usize;
        let md = ((d.depth_or_array_size as usize) >> m).max(1);
        if mw < bw && mh < bh && md < bd {
            has_tail = true;
        } else {
            blocks += mw.div_ceil(bw) * mh.div_ceil(bh) * md.div_ceil(bd);
        }
    }
    blocks + usize::from(has_tail)
}

/// Byte offset of texel `(x, y, z)` within mip 0 of a GFX10 4 KiB-swizzled (`0x105`,
/// `SW_4KB_S` 3D) surface of `bpp` = 1, 2, 4, 8, or 16 byte texels: 4 KiB micro-tiles in
/// `x`, then `y`, then `z` order, with GFX10 `SW_4KB_S` 3D bit interleaving inside each block.
pub fn swizzled_4k_offset(d: &ResourceDesc, bpp: usize, x: usize, y: usize, z: usize) -> Option<usize> {
    let (bw, bh, bd) = swizzled_4k_block_dims(bpp)?;
    let (bx, by) = ((d.width as usize).div_ceil(bw), (d.height as usize).div_ceil(bh));
    let block = (x / bw) + bx * ((y / bh) + by * (z / bd));
    let b = |v: usize, k: usize| (v >> k) & 1;
    let t = match bpp {
        // 16x16x16: x0 x1 z0 y0 z1 y1 x2 z2 y2 x3 z3 y3
        1 => {
            b(x, 0)
                | (b(x, 1) << 1)
                | (b(z, 0) << 2)
                | (b(y, 0) << 3)
                | (b(z, 1) << 4)
                | (b(y, 1) << 5)
                | (b(x, 2) << 6)
                | (b(z, 2) << 7)
                | (b(y, 2) << 8)
                | (b(x, 3) << 9)
                | (b(z, 3) << 10)
                | (b(y, 3) << 11)
        }
        // 8x16x16: (b0) x0 z0 y0 z1 y1 x1 z2 y2 x2 z3 y3
        2 => {
            b(x, 0)
                | (b(z, 0) << 1)
                | (b(y, 0) << 2)
                | (b(z, 1) << 3)
                | (b(y, 1) << 4)
                | (b(x, 1) << 5)
                | (b(z, 2) << 6)
                | (b(y, 2) << 7)
                | (b(x, 2) << 8)
                | (b(z, 3) << 9)
                | (b(y, 3) << 10)
        }
        // 8x16x8: (b0 b1) x0 y0 z0 y1 x1 z1 y2 x2 z2 y3
        4 => {
            b(x, 0)
                | (b(y, 0) << 1)
                | (b(z, 0) << 2)
                | (b(y, 1) << 3)
                | (b(x, 1) << 4)
                | (b(z, 1) << 5)
                | (b(y, 2) << 6)
                | (b(x, 2) << 7)
                | (b(z, 2) << 8)
                | (b(y, 3) << 9)
        }
        // 8x8x8: (b0 b1 b2) x0 z0 y0 x1 z1 y1 x2 z2 y2
        8 => {
            b(x, 0)
                | (b(z, 0) << 1)
                | (b(y, 0) << 2)
                | (b(x, 1) << 3)
                | (b(z, 1) << 4)
                | (b(y, 1) << 5)
                | (b(x, 2) << 6)
                | (b(z, 2) << 7)
                | (b(y, 2) << 8)
        }
        // 4x8x8: (b0..b3) z0 y0 x0 z1 y1 x1 z2 y2
        16 => b(z, 0) | (b(y, 0) << 1) | (b(x, 0) << 2) | (b(z, 1) << 3) | (b(y, 1) << 4) | (b(x, 1) << 5) | (b(z, 2) << 6) | (b(y, 2) << 7),
        _ => return None,
    };
    Some(block * 4096 + t * bpp)
}

/// Diagnosis `HAMLET_DUMP_3D=<dir>`: the first read bytes of up to 12 sampled 3D textures
/// (`<key>_<w>x<h>x<d>_dxgi<f>_layout<l>.bin`), to work out their layout. `true` once handled.
fn dump(key: u64, raw: &[u8], d: &ResourceDesc) -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = std::env::var_os("HAMLET_DUMP_3D") else { return true };
    if raw.iter().all(|&b| b == 0) {
        return false;
    }
    if N.fetch_add(1, Ordering::Relaxed) >= 12 {
        return true;
    }
    let name = format!("{key:x}_{}x{}x{}_dxgi{}_layout{:x}.bin", d.width, d.height, d.depth_or_array_size, d.format, d.layout);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(std::path::Path::new(&dir).join(name), raw);
    true
}

/// The process-wide tracker.
pub fn sources() -> &'static VolumeSources {
    static S: std::sync::OnceLock<VolumeSources> = std::sync::OnceLock::new();
    S.get_or_init(VolumeSources::default)
}

/// Layouts [`volume_linear`] can read for texels of `bpp` bytes.
pub fn layout_supported(layout: u32, bpp: u32) -> bool {
    matches!(layout, 0 | 0x100) || (layout == 0x105 && swizzled_4k_block_dims(bpp as usize).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lut_desc() -> ResourceDesc {
        ResourceDesc { dimension: 4, width: 17, height: 17, depth_or_array_size: 17, mip_levels: 1, format: 10, layout: 0x105, ..Default::default() }
    }

    #[test]
    fn swizzled_lut_offsets_follow_the_measured_pattern() {
        let d = lut_desc();
        assert_eq!(swizzled_4k_offset(&d, 8, 0, 0, 0), Some(0));
        assert_eq!(swizzled_4k_offset(&d, 8, 1, 0, 0), Some(8));
        assert_eq!(swizzled_4k_offset(&d, 8, 0, 0, 1), Some(16));
        assert_eq!(swizzled_4k_offset(&d, 8, 0, 1, 0), Some(32));
        assert_eq!(swizzled_4k_offset(&d, 8, 7, 7, 7), Some(511 * 8));
        assert_eq!(swizzled_4k_offset(&d, 8, 8, 0, 0), Some(4096));
        assert_eq!(swizzled_4k_offset(&d, 8, 0, 8, 0), Some(3 * 4096));
        assert_eq!(swizzled_4k_offset(&d, 8, 16, 16, 16), Some(26 * 4096));
        assert_eq!(swizzled_4k_offset(&d, 3, 0, 0, 0), None);
        // Every texel of the 17^3 LUT lands on its own 8 bytes inside 27 blocks.
        let mut seen = std::collections::HashSet::new();
        for z in 0..17 {
            for y in 0..17 {
                for x in 0..17 {
                    let o = swizzled_4k_offset(&d, 8, x, y, z).unwrap();
                    assert!(o + 8 <= 27 * 4096 && seen.insert(o));
                }
            }
        }
        // A whole surface converts: texel (x, y, z) holds its own coordinates.
        let mut raw = vec![0u8; 27 * 4096];
        for z in 0..17u16 {
            for y in 0..17u16 {
                for x in 0..17u16 {
                    let o = swizzled_4k_offset(&d, 8, x as usize, y as usize, z as usize).unwrap();
                    raw[o..o + 8].copy_from_slice(&[x as u8, 0, y as u8, 0, z as u8, 0, 1, 0]);
                }
            }
        }
        let lin = volume_linear(&raw, &d).unwrap();
        let at = |x: usize, y: usize, z: usize| ((z * 17 + y) * 17 + x) * 8;
        assert_eq!(&lin[at(3, 5, 9)..at(3, 5, 9) + 6], &[3, 0, 5, 0, 9, 0]);
        assert!(layout_supported(0x105, 1) && layout_supported(0x105, 2) && layout_supported(0x105, 4) && layout_supported(0x105, 8) && layout_supported(0x105, 16));
        assert!(!layout_supported(0x105, 3) && layout_supported(0x100, 4));
    }

    #[test]
    fn swizzled_4k_all_bpp_bijective_and_multimip_offset() {
        for bpp in [1usize, 2, 4, 8, 16] {
            let (bw, bh, bd) = swizzled_4k_block_dims(bpp).unwrap();
            assert_eq!(bw * bh * bd * bpp, 4096, "micro-tile fills 4 KiB for bpp={bpp}");
            let d = ResourceDesc { dimension: 4, width: bw as u64, height: bh as u32, depth_or_array_size: bd as u16, mip_levels: 1, layout: 0x105, ..Default::default() };
            let mut seen = std::collections::HashSet::new();
            for z in 0..bd {
                for y in 0..bh {
                    for x in 0..bw {
                        let o = swizzled_4k_offset(&d, bpp, x, y, z).unwrap();
                        assert!(o % bpp == 0 && o + bpp <= 4096 && seen.insert(o), "collision at ({x},{y},{z}) bpp={bpp}");
                    }
                }
            }
            assert_eq!(seen.len(), 4096 / bpp);
        }
        // Multi-mip 32^3 R8 (mips=6): block 0 = tail (mips 2..5), block 1 = mip 1 (16^3), blocks 2..10 = mip 0 (32^3).
        let d = ResourceDesc { dimension: 4, width: 32, height: 32, depth_or_array_size: 32, mip_levels: 6, format: 61, layout: 0x105, ..Default::default() };
        assert_eq!(swizzled_4k_mip0_block_offset(&d, 16, 16, 16), 2);
        let mut raw = vec![0u8; 10 * 4096];
        let o = 2 * 4096 + swizzled_4k_offset(&d, 1, 19, 7, 25).unwrap();
        raw[o] = 0xA7;
        let lin = volume_linear(&raw, &d).unwrap();
        assert_eq!(lin[(25 * 32 + 7) * 32 + 19], 0xA7);
    }
}
