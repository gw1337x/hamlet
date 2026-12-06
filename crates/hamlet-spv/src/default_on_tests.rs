//! M7-V3 ticket 08: `HAMLET_DIRECT_MESH_EXPORT` and `HAMLET_NARROW_WAVE32` are on by default,
//! and `=0` is the rollback.
//!
//! - Unset turns a flag on; `0` / `false` / `off` / `no` turns it off.
//! - The real environment path: the test binary re-runs [`rollback_child`] with the variable set.
//!   - With `HAMLET_DIRECT_MESH_EXPORT=0`, every hot-set mesh module is bit-identical to the
//!     M7-V2 golden. Narrowing stays on, on a device that supports it.
//!   - With `HAMLET_NARROW_WAVE32=0`, every hot-set compute module is bit-identical to the M7-V2
//!     golden. Direct Mesh Export stays on.
//!   - The codegen variant differs from the all-on default only in the rolled-back flag's bit.
//!   - With neither variable set, both flags are on and change the modules they govern.

use super::wave_geometry_tests::{CORPUS_DIR, HOT_SET, M7_V2_GOLDEN, fnv1a64, hot_set_opts};
use super::*;
use hamlet_ir::{MeshExportPlan, NarrowVerdict, ShaderStage};
use std::path::Path;
use std::process::Command;

const DIRECT_VAR: &str = "HAMLET_DIRECT_MESH_EXPORT";
const NARROW_VAR: &str = "HAMLET_NARROW_WAVE32";
/// Set by the parent test; [`rollback_child`] does nothing without it.
const CHILD_MARK: &str = "HAMLET_DEFAULT_ON_CHILD";
const CHILD_TEST: &str = "default_on_tests::rollback_child";
/// The hot Wave64 compute shader that the verifier accepts.
const CC3F: &str = "Compute_cc3f6347de3e5187.bin";

#[test]
fn flags_default_on_and_zero_rolls_back() {
    for on in [None, Some(""), Some("1"), Some("true"), Some("ON")] {
        assert!(parse_default_on_env(on), "{on:?} keeps the flag on");
    }
    for off in ["0", " 0 ", "false", "FALSE", "off", "OFF", "no", "NO"] {
        assert!(!parse_default_on_env(Some(off)), "{off:?} rolls the flag back");
    }
    set_direct_mesh_export_override(None);
    set_narrow_wave32_override(None);
    if std::env::var_os(DIRECT_VAR).is_none() {
        assert!(direct_mesh_export_enabled(), "{DIRECT_VAR} defaults on");
    }
    if std::env::var_os(NARROW_VAR).is_none() {
        assert!(narrow_wave32_requested(), "{NARROW_VAR} defaults on");
    }
}

#[test]
fn each_flag_zero_reproduces_m7_v2_through_the_environment() {
    if !Path::new(CORPUS_DIR).exists() {
        eprintln!("[default-on] skipping: shader corpus {CORPUS_DIR} not present");
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    for rollback in [None, Some(DIRECT_VAR), Some(NARROW_VAR)] {
        let mut cmd = Command::new(&exe);
        cmd.args(["--exact", CHILD_TEST, "--ignored", "--test-threads=1"])
            .env(CHILD_MARK, "1")
            .env_remove(DIRECT_VAR)
            .env_remove(NARROW_VAR);
        if let Some(var) = rollback {
            cmd.env(var, "0");
        }
        let out = cmd.output().expect("re-run the test binary");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "rollback {rollback:?}: child failed\n--- stdout\n{stdout}\n--- stderr\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Child process of [`each_flag_zero_reproduces_m7_v2_through_the_environment`]: the flags come
/// from the real environment. Only the non-M7-V3 switches are pinned.
#[test]
#[ignore = "run by each_flag_zero_reproduces_m7_v2_through_the_environment"]
fn rollback_child() {
    if std::env::var_os(CHILD_MARK).is_none() {
        return;
    }
    let direct_rollback = std::env::var_os(DIRECT_VAR).is_some();
    let narrow_rollback = std::env::var_os(NARROW_VAR).is_some();
    // A device that can require subgroup size 32 for compute, like the RX 7800 XT.
    set_narrow_wave32_compute_capability(Some(true));
    assert_eq!(direct_mesh_export_enabled(), !direct_rollback, "{DIRECT_VAR}");
    assert_eq!(narrow_wave32_enabled(), !narrow_rollback, "{NARROW_VAR}");

    set_hw_rt_override(Some(true));
    set_legacy_override(Some(false), Some(false));
    set_spv_opt_override(Some(true), Some(false));
    let all_on = {
        set_direct_mesh_export_override(Some(true));
        set_narrow_wave32_override(Some(true));
        let v = codegen_variant_for_sparse_va(true);
        set_direct_mesh_export_override(None);
        set_narrow_wave32_override(None);
        v
    };
    let rolled_bits = (u64::from(direct_rollback) << 6) | (u64::from(narrow_rollback) << 7);
    assert_eq!(
        codegen_variant_for_sparse_va(true),
        all_on & !rolled_bits,
        "the variant differs from the default only in the rolled-back bit"
    );

    let dir = Path::new(CORPUS_DIR);
    for (file, stage, wave32) in HOT_SET {
        let bytes = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let opts = hot_set_opts(stage, wave32);
        let rolled_back = if stage == ShaderStage::Mesh { direct_rollback } else { narrow_rollback };
        // Every golden mode for the rolled-back stage; one mode for a stage whose flag stays on.
        let modes: &[(bool, bool)] =
            if rolled_back { &[(false, true), (false, false), (true, true), (true, false)] } else { &[(true, true)] };
        for &(sparse, fast) in modes {
            let c = {
                let _va = SparseVaGuard::set(sparse);
                set_spv_opt_override(Some(fast), Some(false));
                compile_rdna_to_spirv(&words, &opts).unwrap_or_else(|e| panic!("{file}: {e}"))
            };
            let ctx = format!("{file} sparse {sparse} fast {fast} (rollback direct {direct_rollback} narrow {narrow_rollback})");
            validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("{ctx}: spirv-val:\n{e}"));
            let golden = M7_V2_GOLDEN
                .iter()
                .find(|g| g.0 == file && g.1 == sparse && g.2 == fast)
                .map(|g| (g.3, g.4))
                .expect("golden entry");
            let got = (c.spirv.len(), fnv1a64(&c.spirv));
            assert!(!c.narrowed || file == CC3F, "{ctx}: only the accepted Wave64 compute narrows");
            if stage == ShaderStage::Mesh {
                assert!(matches!(c.mesh_export_plan, Some(MeshExportPlan::Direct { .. })), "{ctx}: {:?}", c.mesh_export_plan);
                assert_eq!(c.subgroup_size, 64, "{ctx}: mesh never narrows");
            }
            let changed_by_flag = !rolled_back && (stage == ShaderStage::Mesh || file == CC3F);
            if changed_by_flag {
                assert_ne!(got, golden, "{ctx}: the default-on flag must change this module");
                if file == CC3F {
                    assert_eq!(c.narrow_wave32.as_ref().map(|r| r.verdict), Some(NarrowVerdict::Ok), "{ctx}");
                    assert!(c.narrowed && c.subgroup_size == 32, "{ctx}: narrowed");
                }
            } else {
                assert_eq!(got, golden, "{ctx}: not bit-identical to M7-V2");
            }
        }
    }
    set_hw_rt_override(None);
    set_legacy_override(None, None);
    set_spv_opt_override(None, None);
    set_narrow_wave32_compute_capability(None);
}
