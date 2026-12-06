//! M7-V3 review finding 4: rollback parity over **every** module the `hamlet-spv` suite emits,
//! not only the hot set (`default_on_tests`).
//!
//! The test re-runs this test binary with `HAMLET_DIRECT_MESH_EXPORT=0`,
//! `HAMLET_NARROW_WAVE32=0` and the module recorder on (`module_record.rs`). Every recorded module
//! that was emitted with both M7-V3 lowerings off is then compared with the module that the
//! M7-V2 suite (`31bf65d`) emitted for the same IR, options and pre-M7-V3 codegen variant
//! (`testdata/m7v2_suite_modules.txt`, recorded with the same hook). They must be bit-identical.
//!
//! Some records are not compared:
//! - Records emitted with a flag forced on by a thread-local override in a test (`flags != 0`).
//! - Programs that M7-V2 never compiled, such as the new M7-V3 kernels.
//!
//! Neither has an M7-V2 reference. The replay must reproduce every manifest module, so a renamed
//! or dropped test cannot quietly shrink the check. Measured at the review fix: 1,793 / 1,793
//! reproduced, plus 141 records with a flag forced on and 150 without an M7-V2 reference.

use crate::module_record::RECORD_VAR;
use std::collections::{HashMap, HashSet};
use std::process::Command;

const MANIFEST: &str = include_str!("testdata/m7v2_suite_modules.txt");
/// The other test that re-runs this binary (its children must not run inside the replay).
const DEFAULT_ON_PARENT: &str = "default_on_tests::each_flag_zero_reproduces_m7_v2_through_the_environment";

#[test]
fn flags_zero_reproduce_m7_v2_for_every_suite_module() {
    if std::env::var_os(RECORD_VAR).is_some() {
        return; // The replay itself.
    }
    let manifest: HashMap<&str, (&str, &str)> = MANIFEST
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            (f[0], (f[1], f[2]))
        })
        .collect();
    let record = std::env::temp_dir().join(format!("hamlet-spv-rollback-suite-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&record);
    let exe = std::env::current_exe().expect("test binary path");
    let out = Command::new(&exe)
        .args(["--skip", "rollback_suite_tests::", "--skip", DEFAULT_ON_PARENT])
        .env(RECORD_VAR, &record)
        .env("HAMLET_DIRECT_MESH_EXPORT", "0")
        .env("HAMLET_NARROW_WAVE32", "0")
        .env_remove("HAMLET_DEFAULT_ON_CHILD")
        .output()
        .expect("re-run the test binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "flags-off replay failed\n--- stdout\n{stdout}\n--- stderr\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&record).expect("module record");
    let _ = std::fs::remove_file(&record);

    let (mut records, mut flagged, mut new) = (0usize, 0usize, 0usize);
    let mut covered: HashSet<&str> = HashSet::new();
    let mut mismatches = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let (key, flags, words, hash) = (f[0], f[1], f[2], f[3]);
        records += 1;
        if flags != "0" {
            flagged += 1;
            continue;
        }
        let Some((&m_key, &(m_words, m_hash))) = manifest.get_key_value(key) else {
            new += 1;
            continue;
        };
        if (words, hash) == (m_words, m_hash) {
            covered.insert(m_key);
        } else {
            mismatches.push(format!("{key}: M7-V2 {m_words} words {m_hash}, flags off {words} words {hash}"));
        }
    }
    eprintln!(
        "[rollback-suite] {records} records: {} manifest modules reproduced bit for bit, {flagged} with a flag forced on, \
         {new} without an M7-V2 reference, {} manifest modules not emitted by the replay",
        covered.len(),
        manifest.len() - covered.len()
    );
    assert!(mismatches.is_empty(), "{} modules differ from M7-V2 with both flags off:\n{}", mismatches.len(), mismatches.join("\n"));
    assert_eq!(covered.len(), manifest.len(), "the flags-off replay must reproduce every M7-V2 suite module");
}
