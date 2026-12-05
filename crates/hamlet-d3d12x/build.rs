//! `HAMLET_COMPILER_ID`: a hash of the RDNA -> SPIR-V compiler sources (`hamlet-rdna`,
//! `hamlet-ir`, `hamlet-spv`) and of `native_compile.rs` (the compile options). The on-disk SPIR-V cache
//! (`spirv_disk.rs`) is keyed by it, so any codegen change starts a new cache file.

use std::path::{Path, PathBuf};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Drop the lines that only exist for the probe: ones containing `@probe`, and blocks between
/// `@probe-begin` and `@probe-end` (markers included). A file without markers is unchanged.
fn strip_probe(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut skip = false;
    for line in b.split_inclusive(|&c| c == b'\n') {
        let has = |pat: &[u8]| line.windows(pat.len()).any(|w| w == pat);
        if has(b"@probe-begin") {
            skip = true;
        } else if has(b"@probe-end") {
            skip = false;
        } else if !skip && !has(b"@probe") {
            out.extend_from_slice(line);
        }
    }
    out
}

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let crates = manifest.parent().expect("crates dir").to_path_buf();
    let mut files = Vec::new();
    for d in ["hamlet-rdna/src", "hamlet-ir/src", "hamlet-spv/src"] {
        let dir = crates.join(d);
        println!("cargo:rerun-if-changed={}", dir.display());
        collect(&dir, &mut files);
    }
    let opts = manifest.join("src").join("native_compile.rs");
    println!("cargo:rerun-if-changed={}", opts.display());
    files.push(opts);
    files.sort();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for f in &files {
        let rel = f.strip_prefix(&crates).unwrap_or(f).to_string_lossy().replace('\\', "/");
        // `HAMLET_PIXEL_PRINTF` (m6 p3m6b): the probe emitter and its tests do not change the
        // SPIR-V of un-probed shaders (pinned by `p3m6b_tests`), so they are not part of the id.
        if rel.ends_with("emit/probe.rs") || rel.ends_with("p3m6b_tests.rs") {
            continue;
        }
        eat(rel.as_bytes());
        eat(&strip_probe(&std::fs::read(f).unwrap_or_default()));
    }
    eat(std::env::var("CARGO_PKG_VERSION").unwrap_or_default().as_bytes());
    println!("cargo:rustc-env=HAMLET_COMPILER_ID={h:016x}");
}
