//! Phase M7-V3 (Ticket 01) Seam A tests: the emitter **wave geometry** prefactor is
//! behaviour-preserving. Hot-set modules (guest Wave64 mesh + compute, and one guest-native
//! Wave32 compute) must lower to SPIR-V bit-identical to the M7-V2 emitter in both sparse-VA
//! modes and both codegen modes. The expected digests were captured from the M7-V2 emitter
//! (commit `31bf65d`) before the prefactor touched any code, so they are an independent oracle.

use super::*;
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use std::path::Path;

/// Shader corpus captured from the title (`m6p3a1` boot). The test skips (with a note) when the
/// directory is absent; when it exists every hot-set file must be present.
pub(crate) const CORPUS_DIR: &str = r"D:\gw\hamlet\runtime-data\m6p3a1\shaders";

/// `(corpus file, stage, guest-native Wave32)`.
pub(crate) const HOT_SET: [(&str, ShaderStage, bool); 5] = [
    ("Geometry_bd395566537897bc.bin", ShaderStage::Mesh, false),
    ("Geometry_162af6a475f5649d.bin", ShaderStage::Mesh, false),
    ("Geometry_5ef77f6f0ce1c9fd.bin", ShaderStage::Mesh, false),
    ("Compute_cc3f6347de3e5187.bin", ShaderStage::Compute, false),
    // Guest-native Wave32 compute (`s_and_saveexec_b32`, `v_mbcnt_lo`, `v_readlane_b32`,
    // `v_readfirstlane_b32`).
    ("Compute_ce7892c0c49f98c0.bin", ShaderStage::Compute, true),
];

/// `(corpus file, sparse_va, fast_codegen, SPIR-V word count, FNV-1a 64 of the word stream)`
/// produced by the M7-V2 emitter.
pub(crate) const M7_V2_GOLDEN: &[(&str, bool, bool, usize, u64)] = &[
    ("Geometry_bd395566537897bc.bin", false, true, 213169, 0x494bcc2eae1661ef),
    ("Geometry_bd395566537897bc.bin", false, false, 504262, 0x24558d046d0c8f01),
    ("Geometry_bd395566537897bc.bin", true, true, 222689, 0x57ab93e63c6f0515),
    ("Geometry_bd395566537897bc.bin", true, false, 421998, 0x1afeb5a6fa9ed293),
    ("Geometry_162af6a475f5649d.bin", false, true, 228416, 0xc3f291447c915ce0),
    ("Geometry_162af6a475f5649d.bin", false, false, 536558, 0x297828462c756068),
    ("Geometry_162af6a475f5649d.bin", true, true, 235054, 0x3d13f58423797365),
    ("Geometry_162af6a475f5649d.bin", true, false, 447664, 0xc8e0a31c1890d6a1),
    ("Geometry_5ef77f6f0ce1c9fd.bin", false, true, 139019, 0xdcf99dc00619c357),
    ("Geometry_5ef77f6f0ce1c9fd.bin", false, false, 327594, 0x5e5fcd31114c78f0),
    ("Geometry_5ef77f6f0ce1c9fd.bin", true, true, 144793, 0x943982166fadda9d),
    ("Geometry_5ef77f6f0ce1c9fd.bin", true, false, 270576, 0x48e84178d4e4207b),
    ("Compute_cc3f6347de3e5187.bin", false, true, 75106, 0x7c1b808ef74a9d02),
    ("Compute_cc3f6347de3e5187.bin", false, false, 159757, 0x029d8485bb2999ad),
    ("Compute_cc3f6347de3e5187.bin", true, true, 72624, 0x1322d4efce3c2ae6),
    ("Compute_cc3f6347de3e5187.bin", true, false, 142716, 0xf69acc612591de66),
    ("Compute_ce7892c0c49f98c0.bin", false, true, 1001340, 0x8216d62fe71afda5),
    ("Compute_ce7892c0c49f98c0.bin", false, false, 2224264, 0x23c3e00601580fed),
    ("Compute_ce7892c0c49f98c0.bin", true, true, 1049115, 0xfe382149f12bda3f),
    ("Compute_ce7892c0c49f98c0.bin", true, false, 1937375, 0xbe58c7c29780ad4e),
];

pub(crate) fn fnv1a64(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub(crate) fn hot_set_opts(stage: ShaderStage, wave32: bool) -> CompileOptions {
    match stage {
        ShaderStage::Mesh => CompileOptions {
            abi: Some(ShaderAbi::from_pgm_rsrc(
                ShaderStage::Mesh,
                0,
                (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11),
                wave32,
            )),
            use_page_table: true,
            local_size: [MESH_LOCAL_SIZE, 1, 1],
            code_va: Some(0x1000_0000),
            ..Default::default()
        },
        ShaderStage::Compute => CompileOptions {
            abi: Some(ShaderAbi::from_pgm_rsrc(
                ShaderStage::Compute,
                0xC0 << 12,
                (16 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
                wave32,
            )),
            use_page_table: true,
            local_size: if wave32 { [32, 1, 1] } else { [64, 1, 1] },
            code_va: Some(0x1000_0000),
            ..Default::default()
        },
        _ => unreachable!("hot set holds mesh and compute shaders only"),
    }
}

#[test]
fn wave_geometry_hot_set_spirv_is_bit_identical_to_m7_v2() {
    let dir = Path::new(CORPUS_DIR);
    if !dir.exists() {
        eprintln!("[wave-geometry] skipping: shader corpus {CORPUS_DIR} not present");
        return;
    }
    // Optional: write every module to this directory for offline diffing.
    let dump_dir = std::env::var_os("HAMLET_SPV_GOLDEN_DUMP").map(std::path::PathBuf::from);
    // Pin every thread-local codegen switch to the live configuration the digests were taken
    // with (`HAMLET_HW_RT=1`, no legacy CFG / BDA, no diag). `HAMLET_BUFFER_BOUNDS` and
    // `HAMLET_NO_LOD_CLAMP` have no override and must be unset.
    let _pins = CodegenPins::live();
    let mut mismatches = Vec::new();
    let mut compared = 0usize;
    for (file, stage, wave32) in HOT_SET {
        let path = dir.join(file);
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("hot-set shader {} missing from the corpus: {e}", path.display()));
        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let opts = hot_set_opts(stage, wave32);
        for sparse in [false, true] {
            for fast in [true, false] {
                let compiled = {
                    let _va = SparseVaGuard::set(sparse);
                    set_spv_opt_override(Some(fast), Some(false));
                    compile_rdna_to_spirv(&words, &opts)
                        .unwrap_or_else(|e| panic!("{file} sparse={sparse} fast={fast}: {e}"))
                };
                compared += 1;
                assert_eq!(compiled.wave32, wave32, "{file}: effective wave size");
                validate_spirv(&compiled.spirv).unwrap_or_else(|e| {
                    panic!("{file} sparse={sparse} fast={fast} spirv-val failed:\n{e}")
                });
                let len = compiled.spirv.len();
                let digest = fnv1a64(&compiled.spirv);
                if let Some(d) = &dump_dir {
                    let name = format!("{file}.sparse{}.fast{}.spv", sparse as u8, fast as u8);
                    let bytes: Vec<u8> = compiled.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(d.join(name), bytes).expect("dump golden module");
                }
                let expected = M7_V2_GOLDEN
                    .iter()
                    .find(|g| g.0 == file && g.1 == sparse && g.2 == fast)
                    .map(|g| (g.3, g.4));
                if expected != Some((len, digest)) {
                    mismatches.push(format!(
                        "    (\"{file}\", {sparse}, {fast}, {len}, 0x{digest:016x}), // expected {expected:x?}"
                    ));
                }
            }
        }
    }
    assert_eq!(compared, M7_V2_GOLDEN.len(), "every golden entry must be compared");
    assert!(
        mismatches.is_empty(),
        "hot-set SPIR-V differs from the M7-V2 emitter:\n{}",
        mismatches.join("\n")
    );
}

/// Thread-local codegen overrides for the golden comparison (Wave32 Narrowing pinned off); cleared (back to the
/// environment) on drop, like the other test guards in this crate.
pub(crate) struct CodegenPins;

impl CodegenPins {
    pub(crate) fn live() -> Self {
        set_hw_rt_override(Some(true));
        set_legacy_override(Some(false), Some(false));
        set_direct_mesh_export_override(Some(false));
        set_narrow_wave32_override(Some(false));
        Self
    }
}

impl Drop for CodegenPins {
    fn drop(&mut self) {
        set_hw_rt_override(None);
        set_legacy_override(None, None);
        set_spv_opt_override(None, None);
        set_direct_mesh_export_override(None);
        set_narrow_wave32_override(None);
    }
}
