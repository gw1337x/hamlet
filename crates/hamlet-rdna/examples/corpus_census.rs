//! Corpus census: `corpus_census <dir> [--ctx <kind-substring>] [--dump <file>]`.
//! Prints the aggregate decode coverage of every raw `.bin` shader in `<dir>` and the
//! histogram of unsupported instruction kinds.

use hamlet_rdna::{census_program, decode_inst, instruction_dwords};
use std::collections::BTreeMap;

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn dump(words: &[u32]) {
    let mut i = 0;
    while i < words.len() {
        match decode_inst(words, i) {
            Ok((inst, len)) => {
                let raw: Vec<String> = words[i..i + len]
                    .iter()
                    .map(|w| format!("{w:08x}"))
                    .collect();
                println!("{:5}: {:<27} {:?}", i, raw.join(" "), inst);
                if inst == hamlet_rdna::Inst::CodeEnd {
                    break;
                }
                i += len;
            }
            Err(e) => {
                let len = instruction_dwords(words, i);
                let n = len.unwrap_or(1);
                let raw: Vec<String> = words[i..(i + n).min(words.len())]
                    .iter()
                    .map(|w| format!("{w:08x}"))
                    .collect();
                println!("{:5}: {:<27} !! {e}", i, raw.join(" "));
                match len {
                    Some(l) => i += l,
                    None => break,
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: corpus_census <dir>");
    let mut ctx: Option<String> = None;
    let mut k = 2;
    while k < args.len() {
        match args[k].as_str() {
            "--dump" => {
                let bytes = std::fs::read(&args[k + 1]).unwrap();
                dump(&words_of(&bytes));
                return;
            }
            "--verify" => {
                verify(dir);
                return;
            }
            "--ctx" => {
                ctx = Some(args[k + 1].clone());
                k += 2;
            }
            _ => k += 1,
        }
    }
    let mut decoded = 0usize;
    let mut unsupported = 0usize;
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut ends: BTreeMap<String, usize> = BTreeMap::new();
    let mut files = 0usize;
    let mut full = 0usize;
    let mut shown = 0usize;
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    entries.sort();
    for path in entries {
        let bytes = std::fs::read(&path).unwrap();
        if bytes.starts_with(b"DXBC") {
            continue;
        }
        let words = words_of(&bytes);
        let c = census_program(&words);
        files += 1;
        decoded += c.instructions;
        unsupported += c.unsupported_instructions;
        if c.is_fully_supported() {
            full += 1;
        }
        let end = format!("{:?}", c.end);
        let end_kind = end.split([' ', '{']).next().unwrap().to_string();
        *ends.entry(end_kind).or_default() += 1;
        for (kind, n) in &c.unsupported_kinds {
            *kinds.entry(kind.clone()).or_default() += n;
        }
        if let Some(want) = &ctx
            && shown < 6
            && c.unsupported_kinds
                .keys()
                .any(|k| k.contains(want.as_str()))
        {
            {
                shown += 1;
                println!("=== {}", path.display());
                // Show context around each failing instruction.
                let mut i = 0;
                let mut printed = 0;
                while i < words.len() && printed < 4 {
                    match decode_inst(&words, i) {
                        Ok((inst, len)) => {
                            if inst == hamlet_rdna::Inst::CodeEnd {
                                break;
                            }
                            i += len;
                        }
                        Err(e) => {
                            let Some(len) = instruction_dwords(&words, i) else {
                                break;
                            };
                            let msg = format!("{e}");
                            let c2 = census_one_kind(&words, i);
                            if c2.contains(want.as_str()) {
                                printed += 1;
                                let lo = i.saturating_sub(3);
                                let raw: Vec<String> = words[lo..(i + len + 2).min(words.len())]
                                    .iter()
                                    .map(|w| format!("{w:08x}"))
                                    .collect();
                                println!("  dw {i} (len {len}): {} | {msg}", raw.join(" "));
                            }
                            i += len;
                        }
                    }
                }
            }
        }
    }
    let total = decoded + unsupported;
    println!(
        "files {files} fully_supported {full} decoded {decoded} unsupported {unsupported} total {total} coverage {:.4}%",
        100.0 * decoded as f64 / total.max(1) as f64
    );
    println!("ends: {ends:?}");
    let mut v: Vec<_> = kinds.into_iter().collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    for (kind, n) in v {
        println!("{n:7}  {kind}");
    }
}

fn census_one_kind(words: &[u32], i: usize) -> String {
    let end = (i + instruction_dwords(words, i).unwrap_or(1)).min(words.len());
    let c = census_program(&words[i..end]);
    c.unsupported_kinds
        .keys()
        .next()
        .cloned()
        .unwrap_or_default()
}

/// Structural verification of the whole corpus: every branch lands on an instruction
/// boundary, every instruction re-encodes bit-exactly, plus an opcode histogram.
fn verify(dir: &str) {
    use hamlet_rdna::{Inst, decode_program, enc::encode_inst};
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_stage: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let (mut bad_branch, mut inexact, mut total, mut files) = (0usize, 0usize, 0usize, 0usize);
    let mut inexact_kinds: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    entries.sort();
    for path in entries {
        let bytes = std::fs::read(&path).unwrap();
        if bytes.starts_with(b"DXBC") {
            continue;
        }
        let words = words_of(&bytes);
        let c = census_program(&words);
        let prog = match decode_program(&words[..c.dwords_scanned]) {
            Ok(p) => p,
            Err(e) => {
                println!("{}: {e}", path.display());
                continue;
            }
        };
        files += 1;
        let stage = path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .split('_')
            .next()
            .unwrap()
            .to_string();
        let starts: std::collections::BTreeSet<u32> =
            prog.instructions.iter().map(|i| i.pc_bytes).collect();
        for d in &prog.instructions {
            total += 1;
            let dbg = format!("{:?}", d.op);
            let variant: String = dbg.chars().take_while(|c| c.is_alphanumeric()).collect();
            let key = match dbg.find("op: ") {
                Some(i) => {
                    let rest = &dbg[i + 4..];
                    let end = rest.find([',', ' ', '}']).unwrap_or(rest.len());
                    let mut k = format!("{variant}::{}", &rest[..end]);
                    if rest[..end].ends_with('(') || rest[..end].contains('(') {
                        let end2 = rest.find(')').unwrap_or(end);
                        k = format!("{variant}::{}", &rest[..=end2.min(rest.len() - 1)]);
                    }
                    k
                }
                None => variant,
            };
            *hist.entry(key.clone()).or_default() += 1;
            *by_stage
                .entry(stage.clone())
                .or_default()
                .entry(key)
                .or_default() += 1;
            if let Inst::Branch { rel_dwords, .. } = d.op {
                let t = (d.pc_bytes + d.size_bytes) as i64 + 4 * rel_dwords as i64;
                if !starts.contains(&(t as u32)) && t as usize != c.dwords_scanned * 4 {
                    bad_branch += 1;
                    println!(
                        "bad branch in {} at {:#x} -> {t:#x}",
                        path.display(),
                        d.pc_bytes
                    );
                }
            }
            let lo = (d.pc_bytes / 4) as usize;
            let raw = &words[lo..lo + (d.size_bytes / 4) as usize];
            let enc = encode_inst(&d.op);
            if enc != raw {
                inexact += 1;
                let e = inexact_kinds
                    .entry(dbg.chars().take(28).collect())
                    .or_insert((0, String::new()));
                e.0 += 1;
                if e.1.is_empty() {
                    e.1 = format!("{raw:08x?} -> {enc:08x?} {dbg}");
                }
            }
        }
    }
    println!(
        "files {files} instructions {total} bad_branches {bad_branch} inexact_reencode {inexact}"
    );
    for (k, (n, ex)) in &inexact_kinds {
        println!("  inexact {n:6} {k}: {ex}");
    }
    let mut v: Vec<_> = hist.into_iter().collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    for (k, n) in v {
        let st: Vec<String> = ["Vertex", "Pixel", "Compute"]
            .iter()
            .map(|s| {
                format!(
                    "{}",
                    by_stage
                        .get(*s)
                        .and_then(|m| m.get(&k))
                        .copied()
                        .unwrap_or(0)
                )
            })
            .collect();
        println!("{n:7} {k:<44} V/P/C {}", st.join("/"));
    }
}
