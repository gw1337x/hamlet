pub mod dxbc;
pub mod fssm;

use serde::Serialize;
use thiserror::Error;

pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
pub const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;

pub const DIR_EXPORT: usize = 0;
pub const DIR_IMPORT: usize = 1;
pub const DIR_RESOURCE: usize = 2;
pub const DIR_EXCEPTION: usize = 3;
pub const DIR_SECURITY: usize = 4;
pub const DIR_BASERELOC: usize = 5;
pub const DIR_DEBUG: usize = 6;
pub const DIR_TLS: usize = 9;
pub const DIR_LOAD_CONFIG: usize = 10;
pub const DIR_IAT: usize = 12;
pub const DIR_DELAY_IMPORT: usize = 13;

pub const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
pub const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
pub const IMAGE_REL_BASED_DIR64: u16 = 10;

pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

#[derive(Debug, Error)]
pub enum PeError {
    #[error("file too small or truncated at offset 0x{offset:x}")]
    Truncated { offset: usize },
    #[error("invalid DOS magic (expected MZ)")]
    InvalidDosMagic,
    #[error("invalid PE signature (expected PE\\0\\0)")]
    InvalidPeSignature,
    #[error("unsupported machine 0x{machine:04x} (expected AMD64 0x8664)")]
    UnsupportedMachine { machine: u16 },
    #[error("unsupported optional header magic 0x{magic:04x} (expected PE32+ 0x020B)")]
    UnsupportedOptionalMagic { magic: u16 },
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct DataDirectory {
    pub rva: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SectionHeader {
    pub name: String,
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub raw_size: u32,
    pub raw_offset: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone, Serialize)]
pub enum ImportSymbol {
    Name { hint: u16, name: String },
    Ordinal(u16),
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportEntry {
    pub symbol: ImportSymbol,
    pub iat_rva: u32,
    pub is_delay_load: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DllImports {
    pub dll_name: String,
    pub is_delay_load: bool,
    pub entries: Vec<ImportEntry>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct BaseRelocation {
    pub rva: u32,
    pub kind: u16,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TlsDirectory {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct RuntimeFunction {
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_rva: u32,
}

/// Parsed clean-room PE32+ (AMD64) executable/DLL header & directories.
#[derive(Debug, Clone, Serialize)]
pub struct PeImage {
    pub image_base: u64,
    pub entry_point_rva: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub subsystem: u16,
    pub dll_characteristics: u16,
    pub data_directories: Vec<DataDirectory>,
    pub sections: Vec<SectionHeader>,
    pub imports: Vec<DllImports>,
    pub relocations: Vec<BaseRelocation>,
    pub tls: Option<TlsDirectory>,
    pub exception_entries_count: usize,
}

fn read_u16(buf: &[u8], off: usize) -> Result<u16, PeError> {
    let slice = buf
        .get(off..off + 2)
        .ok_or(PeError::Truncated { offset: off })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(buf: &[u8], off: usize) -> Result<u32, PeError> {
    let slice = buf
        .get(off..off + 4)
        .ok_or(PeError::Truncated { offset: off })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(buf: &[u8], off: usize) -> Result<u64, PeError> {
    let slice = buf
        .get(off..off + 8)
        .ok_or(PeError::Truncated { offset: off })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(buf: &[u8], off: usize) -> Option<String> {
    let tail = buf.get(off..)?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Some(String::from_utf8_lossy(&tail[..end]).into_owned())
}

impl PeImage {
    pub fn parse(bytes: &[u8]) -> Result<Self, PeError> {
        if bytes.len() < 0x40 {
            return Err(PeError::Truncated { offset: 0 });
        }
        if &bytes[0..2] != b"MZ" {
            return Err(PeError::InvalidDosMagic);
        }
        let pe_off = read_u32(bytes, 0x3C)? as usize;
        if bytes.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
            return Err(PeError::InvalidPeSignature);
        }

        let coff_off = pe_off + 4;
        let machine = read_u16(bytes, coff_off)?;
        if machine != IMAGE_FILE_MACHINE_AMD64 {
            return Err(PeError::UnsupportedMachine { machine });
        }
        let num_sections = read_u16(bytes, coff_off + 2)? as usize;
        let opt_size = read_u16(bytes, coff_off + 16)? as usize;

        let opt_off = coff_off + 20;
        let magic = read_u16(bytes, opt_off)?;
        if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(PeError::UnsupportedOptionalMagic { magic });
        }

        let entry_point_rva = read_u32(bytes, opt_off + 16)?;
        let image_base = read_u64(bytes, opt_off + 24)?;
        let section_alignment = read_u32(bytes, opt_off + 32)?;
        let file_alignment = read_u32(bytes, opt_off + 36)?;
        let size_of_image = read_u32(bytes, opt_off + 56)?;
        let size_of_headers = read_u32(bytes, opt_off + 60)?;
        let subsystem = read_u16(bytes, opt_off + 68)?;
        let dll_characteristics = read_u16(bytes, opt_off + 70)?;
        let num_rva_and_sizes = (read_u32(bytes, opt_off + 108)? as usize).min(16);

        let mut data_directories = Vec::with_capacity(num_rva_and_sizes);
        for i in 0..num_rva_and_sizes {
            let d_off = opt_off + 112 + i * 8;
            data_directories.push(DataDirectory {
                rva: read_u32(bytes, d_off)?,
                size: read_u32(bytes, d_off + 4)?,
            });
        }

        let sec_off = opt_off + opt_size;
        let mut sections = Vec::with_capacity(num_sections);
        for s in 0..num_sections {
            let off = sec_off + s * 40;
            let raw_name = bytes
                .get(off..off + 8)
                .ok_or(PeError::Truncated { offset: off })?;
            let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
            sections.push(SectionHeader {
                name,
                virtual_size: read_u32(bytes, off + 8)?,
                virtual_address: read_u32(bytes, off + 12)?,
                raw_size: read_u32(bytes, off + 16)?,
                raw_offset: read_u32(bytes, off + 20)?,
                characteristics: read_u32(bytes, off + 36)?,
            });
        }

        let mut pe = Self {
            image_base,
            entry_point_rva,
            size_of_image,
            size_of_headers,
            section_alignment,
            file_alignment,
            subsystem,
            dll_characteristics,
            data_directories,
            sections,
            imports: Vec::new(),
            relocations: Vec::new(),
            tls: None,
            exception_entries_count: 0,
        };

        pe.parse_imports(bytes);
        pe.parse_delay_imports(bytes);
        pe.parse_relocations(bytes);
        pe.parse_tls(bytes);
        pe.parse_exception_count();

        Ok(pe)
    }

    pub fn rva_to_file_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.size_of_headers {
            return Some(rva as usize);
        }
        for s in &self.sections {
            let span = s.virtual_size.max(s.raw_size);
            if rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span) {
                let delta = rva - s.virtual_address;
                if delta < s.raw_size {
                    return Some((s.raw_offset + delta) as usize);
                }
                return None;
            }
        }
        None
    }

    pub fn directory(&self, index: usize) -> Option<DataDirectory> {
        self.data_directories
            .get(index)
            .copied()
            .filter(|d| d.rva != 0 && d.size != 0)
    }

    fn parse_imports(&mut self, bytes: &[u8]) {
        let Some(dir) = self.directory(DIR_IMPORT) else {
            return;
        };
        let Some(mut desc_off) = self.rva_to_file_offset(dir.rva) else {
            return;
        };
        loop {
            let Ok(orig_first_thunk) = read_u32(bytes, desc_off) else {
                break;
            };
            let Ok(name_rva) = read_u32(bytes, desc_off + 12) else {
                break;
            };
            let Ok(first_thunk) = read_u32(bytes, desc_off + 16) else {
                break;
            };
            if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
                break;
            }
            let dll_name = self
                .rva_to_file_offset(name_rva)
                .and_then(|o| read_cstr(bytes, o))
                .unwrap_or_else(|| "<unknown>".to_string());

            let lookup_rva = if orig_first_thunk != 0 {
                orig_first_thunk
            } else {
                first_thunk
            };
            let entries = self.parse_thunk_table(bytes, lookup_rva, first_thunk, false);
            self.imports.push(DllImports {
                dll_name,
                is_delay_load: false,
                entries,
            });
            desc_off += 20;
        }
    }

    fn parse_delay_imports(&mut self, bytes: &[u8]) {
        let Some(dir) = self.directory(DIR_DELAY_IMPORT) else {
            return;
        };
        let Some(mut desc_off) = self.rva_to_file_offset(dir.rva) else {
            return;
        };
        loop {
            let Ok(attrs) = read_u32(bytes, desc_off) else {
                break;
            };
            let Ok(name_rva) = read_u32(bytes, desc_off + 4) else {
                break;
            };
            let Ok(iat_rva) = read_u32(bytes, desc_off + 12) else {
                break;
            };
            let Ok(int_rva) = read_u32(bytes, desc_off + 16) else {
                break;
            };
            if name_rva == 0 && iat_rva == 0 && int_rva == 0 {
                break;
            }
            // Delay-load v2 uses RVAs (attrs & 1 != 0); v1 uses VAs.
            let to_rva = |v: u32| {
                if (attrs & 1) != 0 {
                    v
                } else {
                    v.wrapping_sub(self.image_base as u32)
                }
            };
            let dll_name = self
                .rva_to_file_offset(to_rva(name_rva))
                .and_then(|o| read_cstr(bytes, o))
                .unwrap_or_else(|| "<unknown>".to_string());
            let entries = self.parse_thunk_table(bytes, to_rva(int_rva), to_rva(iat_rva), true);
            self.imports.push(DllImports {
                dll_name,
                is_delay_load: true,
                entries,
            });
            desc_off += 32;
        }
    }

    fn parse_thunk_table(
        &self,
        bytes: &[u8],
        lookup_rva: u32,
        iat_rva: u32,
        is_delay_load: bool,
    ) -> Vec<ImportEntry> {
        let mut entries = Vec::new();
        let Some(mut thunk_off) = self.rva_to_file_offset(lookup_rva) else {
            return entries;
        };
        let mut cur_iat_rva = iat_rva;
        while let Ok(val) = read_u64(bytes, thunk_off) {
            if val == 0 {
                break;
            }
            let symbol = if (val & (1u64 << 63)) != 0 {
                ImportSymbol::Ordinal((val & 0xFFFF) as u16)
            } else {
                let hint_name_rva = (val & 0x7FFF_FFFF) as u32;
                if let Some(hn_off) = self.rva_to_file_offset(hint_name_rva) {
                    let hint = read_u16(bytes, hn_off).unwrap_or(0);
                    let name =
                        read_cstr(bytes, hn_off + 2).unwrap_or_else(|| "<invalid>".to_string());
                    ImportSymbol::Name { hint, name }
                } else {
                    ImportSymbol::Ordinal(0)
                }
            };
            entries.push(ImportEntry {
                symbol,
                iat_rva: cur_iat_rva,
                is_delay_load,
            });
            thunk_off += 8;
            cur_iat_rva = cur_iat_rva.wrapping_add(8);
        }
        entries
    }

    fn parse_relocations(&mut self, bytes: &[u8]) {
        let Some(dir) = self.directory(DIR_BASERELOC) else {
            return;
        };
        let Some(base_off) = self.rva_to_file_offset(dir.rva) else {
            return;
        };
        let mut pos = 0usize;
        let limit = dir.size as usize;
        while pos + 8 <= limit {
            let Ok(page_rva) = read_u32(bytes, base_off + pos) else {
                break;
            };
            let Ok(block_size) = read_u32(bytes, base_off + pos + 4) else {
                break;
            };
            if block_size < 8 || pos + (block_size as usize) > limit {
                break;
            }
            let count = ((block_size as usize) - 8) / 2;
            for k in 0..count {
                if let Ok(entry) = read_u16(bytes, base_off + pos + 8 + k * 2) {
                    let kind = entry >> 12;
                    let off = (entry & 0x0FFF) as u32;
                    if kind != IMAGE_REL_BASED_ABSOLUTE {
                        self.relocations.push(BaseRelocation {
                            rva: page_rva + off,
                            kind,
                        });
                    }
                }
            }
            pos += block_size as usize;
        }
    }

    fn parse_tls(&mut self, bytes: &[u8]) {
        let Some(dir) = self.directory(DIR_TLS) else {
            return;
        };
        let Some(off) = self.rva_to_file_offset(dir.rva) else {
            return;
        };
        if let (Ok(s), Ok(e), Ok(idx), Ok(cb), Ok(zf), Ok(ch)) = (
            read_u64(bytes, off),
            read_u64(bytes, off + 8),
            read_u64(bytes, off + 16),
            read_u64(bytes, off + 24),
            read_u32(bytes, off + 32),
            read_u32(bytes, off + 36),
        ) {
            self.tls = Some(TlsDirectory {
                start_address_of_raw_data: s,
                end_address_of_raw_data: e,
                address_of_index: idx,
                address_of_callbacks: cb,
                size_of_zero_fill: zf,
                characteristics: ch,
            });
        }
    }

    fn parse_exception_count(&mut self) {
        if let Some(dir) = self.directory(DIR_EXCEPTION) {
            self.exception_entries_count = (dir.size as usize) / 12;
        }
    }

    /// Total number of imported symbols across all DLLs (including delay-loaded).
    pub fn total_import_count(&self) -> usize {
        self.imports.iter().map(|d| d.entries.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_pe64() -> Vec<u8> {
        let mut buf = vec![0u8; 0x600];
        // DOS header
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // PE signature + COFF
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        buf[0x84..0x86].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        buf[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        buf[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // opt header size
        // Optional header 64 at 0x98
        let opt = 0x98usize;
        buf[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // entry point
        buf[opt + 24..opt + 32].copy_from_slice(&0x14000_0000u64.to_le_bytes()); // image base
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // section align
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // file align
        buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // size of image
        buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // size of headers
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // 16 data dirs
        // Section header at 0x98 + 0xF0 = 0x188
        let sec = opt + 0xF0;
        buf[sec..sec + 5].copy_from_slice(b".text");
        buf[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes()); // vsize
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // va
        buf[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // raw size
        buf[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // raw off
        buf[sec + 36..sec + 40].copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE).to_le_bytes());
        buf
    }

    #[test]
    fn parse_minimal_pe32_plus() {
        let bytes = build_minimal_pe64();
        let pe = PeImage::parse(&bytes).expect("minimal PE64 must parse");
        assert_eq!(pe.image_base, 0x14000_0000);
        assert_eq!(pe.entry_point_rva, 0x1000);
        assert_eq!(pe.sections.len(), 1);
        assert_eq!(pe.sections[0].name, ".text");
        assert_eq!(pe.rva_to_file_offset(0x1040), Some(0x240));
    }
}
