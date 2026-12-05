use hamlet_pe::dxbc::{DxbcContainer, DxbcSummary, fnv1a_64};
use hamlet_pe::fssm::{NativeShaderMetadata, extract_native_shaders};
use hamlet_rdna::census_program;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CapturedStage {
    Compute,
    Vertex,
    Pixel,
    Geometry,
    Hull,
    Domain,
    Mesh,
    Amplification,
    Unknown,
}

#[derive(Debug, Clone, Serialize)]
pub struct CapturedShaderRecord {
    pub hash_hex: String,
    pub stage: CapturedStage,
    pub byte_len: usize,
    pub dxbc: Option<DxbcSummary>,
    pub fssm_stages: Vec<NativeShaderMetadata>,
    pub raw_rdna_decoded_insts: Option<usize>,
    pub raw_rdna_unsupported_insts: usize,
    pub raw_rdna_first_error: Option<String>,
}

#[derive(Debug, Default, Serialize)]
pub struct ShaderCaptureReport {
    pub unique_shaders: usize,
    pub total_submissions: u64,
    pub fourcc_histogram: BTreeMap<String, u64>,
    pub decoded_family_histogram: BTreeMap<String, usize>,
    pub unsupported_opcode_histogram: BTreeMap<String, usize>,
    pub shaders: Vec<CapturedShaderRecord>,
}

/// Deduplicating shader capture & tolerant decode-census sink for Milestone 2 PSO interception.
pub struct ShaderCaptureSink {
    dump_dir: Option<PathBuf>,
    inner: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    total_submissions: u64,
    by_hash: BTreeMap<u64, CapturedShaderRecord>,
    fourcc_histogram: BTreeMap<String, u64>,
    decoded_family_histogram: BTreeMap<String, usize>,
    unsupported_opcode_histogram: BTreeMap<String, usize>,
}

impl ShaderCaptureSink {
    pub fn new(dump_dir: Option<PathBuf>) -> Self {
        if let Some(ref d) = dump_dir {
            let _ = std::fs::create_dir_all(d);
        }
        Self {
            dump_dir,
            inner: Mutex::new(CaptureState::default()),
        }
    }

    pub fn capture(&self, stage: CapturedStage, bytes: &[u8]) -> u64 {
        let hash = fnv1a_64(bytes);
        let mut guard = self.inner.lock().unwrap();
        guard.total_submissions += 1;
        if guard.by_hash.contains_key(&hash) {
            return hash;
        }

        let parsed_dxbc = DxbcContainer::parse(bytes);
        let dxbc = parsed_dxbc.as_ref().map(|c| c.summary());
        if let Some(ref summary) = dxbc {
            for fcc in &summary.chunk_fourccs {
                *guard.fourcc_histogram.entry(fcc.clone()).or_insert(0) += 1;
            }
        }

        let mut fssm_stages = Vec::new();
        let mut decoded_total = 0usize;
        let mut unsupported_total = 0usize;
        let mut has_rdna = false;
        let mut first_err: Option<String> = None;

        let mut run_census = |code: &[u8]| {
            if code.len() < 4 || (code.len() % 4) != 0 {
                return;
            }
            let words: Vec<u32> = code
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let census = census_program(&words);
            has_rdna = true;
            decoded_total += census.instructions;
            unsupported_total += census.unsupported_instructions;
            for (fam, cnt) in &census.family_counts {
                *guard
                    .decoded_family_histogram
                    .entry(format!("{fam:?}"))
                    .or_insert(0) += *cnt;
            }
            for (kind, cnt) in &census.unsupported_kinds {
                *guard
                    .unsupported_opcode_histogram
                    .entry(kind.clone())
                    .or_insert(0) += *cnt;
            }
            if first_err.is_none() {
                first_err = census
                    .first_unsupported
                    .as_ref()
                    .map(|f| format!("dw {}: {}", f.offset_dwords, f.error));
            }
        };

        if let Some(ref container) = parsed_dxbc {
            let extracted = extract_native_shaders(container);
            for sh in extracted {
                run_census(&sh.code_bytes);
                fssm_stages.push(sh.meta);
            }
        } else {
            run_census(bytes);
        }

        let raw_rdna_decoded_insts = has_rdna.then_some(decoded_total);
        let raw_rdna_unsupported_insts = unsupported_total;
        let raw_rdna_first_error = first_err;

        let hash_hex = format!("{hash:016x}");
        if let Some(ref dir) = self.dump_dir {
            let _ = std::fs::write(dir.join(format!("{stage:?}_{hash_hex}.bin")), bytes);
        }

        guard.by_hash.insert(
            hash,
            CapturedShaderRecord {
                hash_hex,
                stage,
                byte_len: bytes.len(),
                dxbc,
                fssm_stages,
                raw_rdna_decoded_insts,
                raw_rdna_unsupported_insts,
                raw_rdna_first_error,
            },
        );
        hash
    }

    pub fn report(&self) -> ShaderCaptureReport {
        let guard = self.inner.lock().unwrap();
        ShaderCaptureReport {
            unique_shaders: guard.by_hash.len(),
            total_submissions: guard.total_submissions,
            fourcc_histogram: guard.fourcc_histogram.clone(),
            decoded_family_histogram: guard.decoded_family_histogram.clone(),
            unsupported_opcode_histogram: guard.unsupported_opcode_histogram.clone(),
            shaders: guard.by_hash.values().cloned().collect(),
        }
    }

    pub fn write_report(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&self.report()).unwrap_or_default();
        std::fs::write(path, json)
    }
}
