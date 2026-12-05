//! Clean-room extractor for Xbox Series X|S native RDNA 2 (`gfx1030`) shader payloads
//! wrapped inside DXBC `DXIL` / `ACCC` chunks (`XDAT` → `XBCH` (zlib) / `FSSM`).

use crate::dxbc::DxbcContainer;
use flate2::read::ZlibDecoder;
use serde::Serialize;
use std::io::Read;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum NativeStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    Ms,
    Cs,
}

#[derive(Debug, Clone, Serialize)]
pub struct NativeShaderMetadata {
    pub stage: NativeStage,
    pub code_len_bytes: usize,
    pub wave32: bool,
    pub lds_byte_size: u32,
    pub vgpr_count: u32,
    pub sgpr_count: u32,
    pub compute_pgm_rsrc2: Option<u32>,
    pub thread_group_size: Option<[u32; 3]>,
}

#[derive(Debug, Clone)]
pub struct ExtractedNativeShader {
    pub meta: NativeShaderMetadata,
    pub code_bytes: Vec<u8>,
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Extract any embedded native RDNA 2 (`FSSM`) shader stages from a parsed DXBC container.
pub fn extract_native_shaders(dxbc: &DxbcContainer<'_>) -> Vec<ExtractedNativeShader> {
    let mut out = Vec::new();
    for chunk in &dxbc.chunks {
        if &chunk.fourcc != b"DXIL" && &chunk.fourcc != b"ACCC" && &chunk.fourcc != b"ILDB" {
            continue;
        }
        // Locate "XDAT" magic (typically at +0x18 inside DXIL/ACCC, or directly at +0x00).
        let Some(xdat_off) = find_magic(chunk.data, b"XDAT", 0x40) else {
            continue;
        };
        if let Some(fssm_payload) = extract_fssm_from_xdat(chunk.data, xdat_off) {
            parse_fssm_payload(&fssm_payload, &mut out);
        }
    }
    out
}

fn find_magic(data: &[u8], magic: &[u8; 4], max_scan: usize) -> Option<usize> {
    let limit = data.len().min(max_scan);
    if limit < 4 {
        return None;
    }
    for i in 0..=(limit - 4) {
        if &data[i..i + 4] == magic {
            return Some(i);
        }
    }
    None
}

fn extract_fssm_from_xdat(chunk_data: &[u8], xdat_off: usize) -> Option<Vec<u8>> {
    let xdat = chunk_data.get(xdat_off..)?;
    if xdat.len() < 12 || &xdat[0..4] != b"XDAT" {
        return None;
    }
    let count = rd_u32(xdat, 4)? as usize;
    if count == 0 || count > 64 || 12 + count * 12 > xdat.len() {
        return None;
    }
    for i in 0..count {
        let e = 12 + i * 12;
        let kind = rd_u32(xdat, e)?;
        let off = rd_u32(xdat, e + 4)? as usize;
        let size = rd_u32(xdat, e + 8)? as usize;
        let end = off.checked_add(size)?;
        // In real Xbox Series X|S DXIL/ACCC chunks, XDAT entry offsets are relative to the start
        // of the enclosing chunk (before the 24-byte DXIL program header). Fall back to XDAT-relative
        // offsets when XDAT stands alone.
        let candidates = [chunk_data.get(off..end), xdat.get(off..end)];
        for entry in candidates.into_iter().flatten() {
            if kind == 0x0d && entry.len() >= 24 && &entry[0..4] == b"XBCH" {
                // XBCH header: magic(4), version(4), packed_size(8), unpacked_size(8), zlib stream...
                let unpacked = rd_u64(entry, 16)? as usize;
                if unpacked > 64 * 1024 * 1024 {
                    continue;
                }
                let mut dec = ZlibDecoder::new(&entry[24..]);
                let mut buf = Vec::with_capacity(unpacked.min(4 * 1024 * 1024));
                if dec.read_to_end(&mut buf).is_ok() {
                    if let Some(payload) = unwrap_fssm_header(&buf) {
                        return Some(payload.to_vec());
                    }
                }
            } else if kind == 0x0c {
                if let Some(payload) = unwrap_fssm_header(entry) {
                    return Some(payload.to_vec());
                }
            }
        }
    }
    None
}

fn unwrap_fssm_header(buf: &[u8]) -> Option<&[u8]> {
    if buf.len() < 16 || &buf[0..4] != b"FSSM" {
        return None;
    }
    let payload_size = rd_u64(buf, 8)? as usize;
    let payload = buf.get(16..)?;
    Some(&payload[..payload.len().min(payload_size)])
}

fn parse_fssm_payload(payload: &[u8], out: &mut Vec<ExtractedNativeShader>) {
    const DEAD: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const STAGE_SLOTS: [(usize, NativeStage); 8] = [
        (0x08, NativeStage::Ls),
        (0x10, NativeStage::Hs),
        (0x18, NativeStage::Es),
        (0x20, NativeStage::Gs),
        (0x28, NativeStage::Vs),
        (0x30, NativeStage::Ps),
        (0x48, NativeStage::Ms),
        (0x60, NativeStage::Cs),
    ];

    for (slot_off, stage) in STAGE_SLOTS {
        let Some(rec_off) = rd_u64(payload, slot_off) else {
            continue;
        };
        if rec_off == 0 || rec_off == DEAD || (rec_off as usize) + 0x54 > payload.len() {
            continue;
        }
        let r = rec_off as usize;
        let Some(code_off) = rd_u64(payload, r) else {
            continue;
        };
        let Some(code_size) = rd_u64(payload, r + 8) else {
            continue;
        };
        if code_size == 0 || code_size > 16 * 1024 * 1024 || (code_size % 4) != 0 {
            continue;
        }
        let c_start = code_off as usize;
        let Some(code) = payload.get(c_start..c_start.saturating_add(code_size as usize)) else {
            continue;
        };
        let flags = rd_u32(payload, r + 0x14).unwrap_or(0);
        let wave32 = (flags & (1 << 5)) != 0;
        let lds_byte_size = rd_u32(payload, r + 0x4c).unwrap_or(0);
        let reg_word = rd_u32(payload, r + 0x50).unwrap_or(0);
        let vgpr_count = reg_word & 0xFFFF;
        let sgpr_count = (reg_word >> 16) & 0xFFFF;

        let (compute_pgm_rsrc2, thread_group_size) = if stage == NativeStage::Cs {
            let cs_meta = r + 0x54 + 0x24;
            let rsrc2 = rd_u32(payload, cs_meta);
            let tg = match (
                rd_u32(payload, cs_meta + 4),
                rd_u32(payload, cs_meta + 8),
                rd_u32(payload, cs_meta + 12),
            ) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => None,
            };
            (rsrc2, tg)
        } else {
            (None, None)
        };

        out.push(ExtractedNativeShader {
            meta: NativeShaderMetadata {
                stage,
                code_len_bytes: code.len(),
                wave32,
                lds_byte_size,
                vgpr_count,
                sgpr_count,
                compute_pgm_rsrc2,
                thread_group_size,
            },
            code_bytes: code.to_vec(),
        });
    }
}

/// Scan a raw binary buffer (such as an executable or shader pack) for valid embedded DXBC blobs
/// and return byte slices for each valid `DxbcContainer`.
pub fn scan_embedded_dxbc(bytes: &[u8]) -> Vec<&[u8]> {
    let mut found = Vec::new();
    let mut pos = 0usize;
    while pos + 32 <= bytes.len() {
        if let Some(rel) = bytes[pos..].windows(4).position(|w| w == b"DXBC") {
            let start = pos + rel;
            if start + 32 <= bytes.len() {
                let total = u32::from_le_bytes([
                    bytes[start + 24],
                    bytes[start + 25],
                    bytes[start + 26],
                    bytes[start + 27],
                ]) as usize;
                if total >= 32 && total <= 64 * 1024 * 1024 && start + total <= bytes.len() {
                    let slice = &bytes[start..start + total];
                    if DxbcContainer::parse(slice).is_some() {
                        found.push(slice);
                        pos = start + total;
                        continue;
                    }
                }
            }
            pos = start + 4;
        } else {
            break;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    #[test]
    fn extract_synthetic_xdat_xbch_fssm_compute() {
        // Build a synthetic FSSM payload with a Compute stage at slot +0x60 containing 2 RDNA dwords.
        let mut payload = vec![0u8; 0x200];
        let rec_off = 0x80usize;
        let code_off = 0x180usize;
        payload[0x60..0x68].copy_from_slice(&(rec_off as u64).to_le_bytes());
        payload[rec_off..rec_off + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[rec_off + 8..rec_off + 16].copy_from_slice(&8u64.to_le_bytes());
        payload[rec_off + 0x14..rec_off + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes()); // wave32
        payload[rec_off + 0x4c..rec_off + 0x50].copy_from_slice(&4096u32.to_le_bytes()); // LDS
        payload[rec_off + 0x54 + 0x24..rec_off + 0x54 + 0x28].copy_from_slice(&0x1234u32.to_le_bytes());
        // s_nop 0; s_endpgm
        payload[code_off..code_off + 4].copy_from_slice(&0xBF80_0000u32.to_le_bytes());
        payload[code_off + 4..code_off + 8].copy_from_slice(&0xBF81_0000u32.to_le_bytes());

        let mut fssm = Vec::new();
        fssm.extend_from_slice(b"FSSM");
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).unwrap();
        let packed = enc.finish().unwrap();

        let mut xbch = Vec::new();
        xbch.extend_from_slice(b"XBCH");
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(packed.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&packed);

        let mut xdat = Vec::new();
        xdat.extend_from_slice(b"XDAT");
        xdat.extend_from_slice(&1u32.to_le_bytes());
        xdat.extend_from_slice(&0u32.to_le_bytes());
        xdat.extend_from_slice(&0x0du32.to_le_bytes());
        xdat.extend_from_slice(&24u32.to_le_bytes()); // offset of XBCH
        xdat.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
        xdat.extend_from_slice(&xbch);

        let mut dxil_chunk = vec![0u8; 0x18];
        dxil_chunk.extend_from_slice(&xdat);

        // Wrap in DXBC
        let chunk_off = 36u32;
        let total = chunk_off + 8 + dxil_chunk.len() as u32;
        let mut dxbc_bytes = Vec::new();
        dxbc_bytes.extend_from_slice(b"DXBC");
        dxbc_bytes.extend_from_slice(&[0u8; 16]);
        dxbc_bytes.extend_from_slice(&1u32.to_le_bytes());
        dxbc_bytes.extend_from_slice(&total.to_le_bytes());
        dxbc_bytes.extend_from_slice(&1u32.to_le_bytes());
        dxbc_bytes.extend_from_slice(&chunk_off.to_le_bytes());
        dxbc_bytes.extend_from_slice(b"DXIL");
        dxbc_bytes.extend_from_slice(&(dxil_chunk.len() as u32).to_le_bytes());
        dxbc_bytes.extend_from_slice(&dxil_chunk);

        let container = DxbcContainer::parse(&dxbc_bytes).expect("DXBC must parse");
        let extracted = extract_native_shaders(&container);
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].meta.stage, NativeStage::Cs);
        assert!(extracted[0].meta.wave32);
        assert_eq!(extracted[0].meta.lds_byte_size, 4096);
        assert_eq!(extracted[0].meta.compute_pgm_rsrc2, Some(0x1234));
        assert_eq!(extracted[0].code_bytes.len(), 8);
    }
}
