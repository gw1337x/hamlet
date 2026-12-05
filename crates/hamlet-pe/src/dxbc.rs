use serde::Serialize;

/// A single chunk inside a DXBC shader container.
#[derive(Debug, Clone)]
pub struct DxbcChunk<'a> {
    pub fourcc: [u8; 4],
    pub data: &'a [u8],
}

impl<'a> DxbcChunk<'a> {
    pub fn fourcc_str(&self) -> String {
        String::from_utf8_lossy(&self.fourcc).into_owned()
    }
}

/// Summary metadata of a parsed DXBC container (serializable for shader telemetry).
#[derive(Debug, Clone, Serialize)]
pub struct DxbcSummary {
    pub total_size: u32,
    pub chunk_fourccs: Vec<String>,
    pub chunk_sizes: Vec<usize>,
}

/// Parsed DXBC container referencing slices of the original shader blob.
#[derive(Debug, Clone)]
pub struct DxbcContainer<'a> {
    pub hash: [u8; 16],
    pub total_size: u32,
    pub chunks: Vec<DxbcChunk<'a>>,
}

impl<'a> DxbcContainer<'a> {
    /// Parse a clean-room DXBC binary container (`"DXBC"` magic header).
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
            return None;
        }
        let mut hash = [0u8; 16];
        hash.copy_from_slice(&bytes[4..20]);
        let total_size = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let chunk_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
        if chunk_count > 256 || bytes.len() < 32 + chunk_count * 4 {
            return None;
        }

        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let off_pos = 32 + i * 4;
            let off = u32::from_le_bytes([
                bytes[off_pos],
                bytes[off_pos + 1],
                bytes[off_pos + 2],
                bytes[off_pos + 3],
            ]) as usize;
            if off + 8 > bytes.len() {
                return None;
            }
            let fourcc = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            let size = u32::from_le_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]) as usize;
            let end = off.checked_add(8)?.checked_add(size)?;
            if end > bytes.len() {
                return None;
            }
            chunks.push(DxbcChunk {
                fourcc,
                data: &bytes[off + 8..end],
            });
        }

        Some(Self {
            hash,
            total_size,
            chunks,
        })
    }

    pub fn find_chunk(&self, fourcc: &[u8; 4]) -> Option<&DxbcChunk<'a>> {
        self.chunks.iter().find(|c| &c.fourcc == fourcc)
    }

    pub fn summary(&self) -> DxbcSummary {
        DxbcSummary {
            total_size: self.total_size,
            chunk_fourccs: self.chunks.iter().map(|c| c.fourcc_str()).collect(),
            chunk_sizes: self.chunks.iter().map(|c| c.data.len()).collect(),
        }
    }
}

/// Stable 64-bit FNV-1a hash for shader blob deduplication.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_synthetic_dxbc() {
        let payload = b"HELLO_SHADER";
        let chunk_off = 36u32;
        let total = chunk_off + 8 + payload.len() as u32;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&total.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&chunk_off.to_le_bytes());
        buf.extend_from_slice(b"RDNA");
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);

        let dxbc = DxbcContainer::parse(&buf).expect("DXBC must parse");
        assert_eq!(dxbc.chunks.len(), 1);
        assert_eq!(dxbc.chunks[0].fourcc_str(), "RDNA");
        assert_eq!(dxbc.chunks[0].data, payload);
    }
}
