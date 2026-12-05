//! `hamlet-cli compile-shaders <dir> [--json <out>] [--no-val] [--only <substr>]`: offline
//! decode + SPIR-V 1.6 compile + `spirv-val --target-env vulkan1.4` census over a
//! `--dump-shaders` directory (`{Stage}_{hash}.bin` raw RDNA 2 blobs).
//!
//! ABI (no PSO registers are stored with the dump): compute uses 6 user SGPRs, TGID X/Y/Z and
//! work-item ids x/y/z (the measured layout of the dispatched title kernels), 64 KiB LDS when
//! the code uses LDS; vertex / pixel use the 16-user-SGPR intro ABI of the live runtime.
//! Geometry blobs (RDNA 2 NGG primitive shaders) compile as `MeshEXT` with the measured NGG
//! ABI (`m6_p3a1_results.md` section 4: GS `RSRC1 = 0x022c0343`, `RSRC2 = 0x00090022`,
//! 17 user SGPRs) and 16 KiB of workgroup LDS.

use anyhow::Result;
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::census_program;
use hamlet_spv::{SpvError, compile_rdna_to_spirv, validate_spirv};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, Serialize)]
pub struct ShaderRow {
    pub hash: String,
    pub stage: String,
    pub bytes: usize,
    pub decode_ok: bool,
    pub first_decode_error: Option<String>,
    pub unsupported_kinds: BTreeMap<String, usize>,
    /// `None` = not attempted (stage has no emitter, or decode failed).
    pub compile_ok: Option<bool>,
    pub first_emit_error: Option<String>,
    pub spirv_val_ok: Option<bool>,
    pub spirv_val_message: Option<String>,
    pub abi_source: &'static str,
    /// SPIR-V words of the emitted module (m6 p3e).
    pub spirv_words: Option<usize>,
    /// Control-flow class (`A` single block, `B` acyclic, `C` loops, `D` irreducible).
    pub cfg_class: Option<char>,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct StageTotals {
    pub total: usize,
    pub decode_ok: usize,
    pub compile_attempted: usize,
    pub compile_ok: usize,
    pub spirv_val_ok: usize,
}

#[derive(Debug, Serialize)]
pub struct CompileCensus {
    pub dir: String,
    pub spirv_val: bool,
    /// Synthetic guest code VA given to `s_getpc_b64` (`None` = unknown, as at run time).
    pub code_va: Option<u64>,
    pub stages: BTreeMap<String, StageTotals>,
    /// Decoder unsupported-kind histogram (instructions), all stages.
    pub decode_kinds: BTreeMap<String, usize>,
    /// Decoder first-error histogram (shaders) per stage.
    pub decode_first_errors: BTreeMap<String, BTreeMap<String, usize>>,
    /// Emitter / IR first-error key -> shaders, per stage.
    pub emit_errors: BTreeMap<String, BTreeMap<String, usize>>,
    /// spirv-val first error line -> shaders.
    pub val_errors: BTreeMap<String, usize>,
    pub shaders: Vec<ShaderRow>,
}

fn stage_of(name: &str) -> &str {
    name.split('_').next().unwrap_or("Unknown")
}

/// Short key for an emit error: the `Inst` variant plus the first field (op), so rows of the
/// same instruction kind group together.
fn emit_key(e: &SpvError) -> String {
    match e {
        SpvError::UnimplementedInstruction { inst, .. } => {
            let mut key: String = inst.chars().take_while(|&c| c != ',' && c != '}').collect();
            key.truncate(90);
            // Image ops: name the modifiers that are set (the usual reason for a reject).
            if inst.starts_with("Mimg(") {
                let flags: Vec<&str> = [
                    "unrm", "glc", "slc", "dlc", "r128", "tfe", "lwe", "a16", "d16",
                ]
                .into_iter()
                .filter(|f| inst.contains(&format!("{f}: true")))
                .collect();
                let dim = inst
                    .split("dim: ")
                    .nth(1)
                    .and_then(|r| r.split(',').next())
                    .unwrap_or("?");
                key = format!("{key} {dim} [{}]", flags.join(","));
            }
            if inst.starts_with("Dpp(") {
                let ctrl = inst
                    .split("ctrl: ")
                    .nth(1)
                    .and_then(|r| r.split(['{', ',']).next())
                    .unwrap_or("?");
                let dc = inst
                    .split("dpp_ctrl: ")
                    .nth(1)
                    .and_then(|r| r.split(',').next())
                    .map(|v| format!(" ctrl={v}"))
                    .unwrap_or_default();
                key = format!("{key} {}{dc}", ctrl.trim());
            }
            format!("UNIMPL {}", key.trim())
        }
        SpvError::Decode(d) => {
            let msg = format!("{d}");
            let msg = msg.split(" at dword").next().unwrap_or(&msg).to_string();
            format!("DECODE {msg}").chars().take(100).collect()
        }
        SpvError::Ir(i) => format!("IR {i}").chars().take(100).collect(),
        other => format!("OTHER {other}").chars().take(100).collect(),
    }
}

fn opts_for(stage: ShaderStage, code_va: Option<u64>) -> CompileOptions {
    let mut o = opts_for_stage(stage);
    o.code_va = code_va;
    o
}

/// Measured NGG GS program registers (m6 p3a1 section 4.1).
pub const NGG_GS_RSRC1: u32 = 0x022c_0343;
pub const NGG_GS_RSRC2: u32 = 0x0009_0022;
/// Workgroup LDS given to every mesh shader (12 B used by 7,492 of 7,498; the largest static
/// reach is 10,380 B).
pub const MESH_LDS_BYTES: u32 = 16 * 1024;

pub fn opts_for_stage(stage: ShaderStage) -> CompileOptions {
    match stage {
        ShaderStage::Compute => {
            // 6 user SGPRs, TGID_X/Y/Z_EN, TIDIG_COMP_CNT = 2 (xyz).
            let rsrc2 = (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11);
            CompileOptions {
                local_size: [64, 1, 1],
                abi: Some(ShaderAbi::from_pgm_rsrc(stage, 0, rsrc2, false)),
                use_page_table: true,
                lds_bytes: 65_536,
                ..Default::default()
            }
        }
        ShaderStage::Mesh => CompileOptions {
            local_size: [hamlet_ir::MESH_LOCAL_SIZE, 1, 1],
            abi: Some(ShaderAbi::from_pgm_rsrc(stage, NGG_GS_RSRC1, NGG_GS_RSRC2, false)),
            use_page_table: true,
            lds_bytes: MESH_LDS_BYTES,
            ..Default::default()
        },
        _ => {
            let abi = ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, false);
            CompileOptions {
                abi: Some(if stage == ShaderStage::Pixel {
                    abi.with_ps_input_ena(0x2)
                } else {
                    abi
                }),
                use_page_table: true,
                ..Default::default()
            }
        }
    }
}

fn census_one(path: &Path, validate: bool, code_va: Option<u64>) -> Option<ShaderRow> {
    let name = path.file_stem()?.to_string_lossy().to_string();
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || bytes.len() % 4 != 0 || bytes.starts_with(b"DXBC") {
        return None;
    }
    let stage_name = stage_of(&name).to_string();
    let hash = name.split('_').nth(1).unwrap_or("").to_string();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let census = census_program(&words);
    let decode_ok = census.unsupported_instructions == 0;
    let mut row = ShaderRow {
        hash,
        stage: stage_name.clone(),
        bytes: bytes.len(),
        decode_ok,
        first_decode_error: census
            .first_unsupported
            .as_ref()
            .map(|f| format!("dw {}: {}", f.offset_dwords, f.error)),
        unsupported_kinds: census.unsupported_kinds.clone(),
        compile_ok: None,
        first_emit_error: None,
        spirv_val_ok: None,
        spirv_val_message: None,
        abi_source: if code_va.is_some() { "fixed+code_va" } else { "fixed" },
        spirv_words: None,
        cfg_class: None,
    };
    let stage = match stage_name.as_str() {
        "Compute" => ShaderStage::Compute,
        "Vertex" => ShaderStage::Vertex,
        "Pixel" => ShaderStage::Pixel,
        "Geometry" => ShaderStage::Mesh,
        _ => return Some(row),
    };
    match compile_rdna_to_spirv(&words, &opts_for(stage, code_va)) {
        Ok(c) => {
            row.compile_ok = Some(true);
            row.spirv_words = Some(c.spirv.len());
            row.cfg_class = Some(c.cfg_class.letter());
            if validate {
                match validate_spirv(&c.spirv) {
                    Ok(()) => row.spirv_val_ok = Some(true),
                    Err(e) => {
                        row.spirv_val_ok = Some(false);
                        let msg = format!("{e}");
                        let line = msg
                            .lines()
                            .find(|l| l.contains("error"))
                            .unwrap_or(msg.lines().next().unwrap_or("?"));
                        row.spirv_val_message = Some(line.chars().take(240).collect());
                    }
                }
            }
        }
        Err(e) => {
            row.compile_ok = Some(false);
            row.first_emit_error = Some(emit_key(&e));
        }
    }
    Some(row)
}

/// m6 p3e: control-flow classes and SPIR-V word counts of the compiled modules, per stage.
fn print_cfg_and_size(shaders: &[ShaderRow]) {
    println!(
        "-- lowering: {} (HAMLET_LEGACY_CFG={}, HAMLET_LEGACY_BDA={})",
        if hamlet_spv::legacy_cfg() { "legacy OpSwitch" } else { "structured" },
        u8::from(hamlet_spv::legacy_cfg()),
        u8::from(hamlet_spv::legacy_bda())
    );
    println!("stage     A      B      C      D   | words p50      p95      max        total");
    let mut stages: Vec<&str> = shaders.iter().map(|r| r.stage.as_str()).collect();
    stages.sort();
    stages.dedup();
    stages.push("ALL");
    for st in stages {
        let rows: Vec<&ShaderRow> =
            shaders.iter().filter(|r| (st == "ALL" || r.stage == st) && r.spirv_words.is_some()).collect();
        if rows.is_empty() {
            continue;
        }
        let class = |c: char| rows.iter().filter(|r| r.cfg_class == Some(c)).count();
        let mut w: Vec<usize> = rows.iter().filter_map(|r| r.spirv_words).collect();
        w.sort_unstable();
        let pct = |p: f64| w[((w.len() - 1) as f64 * p).round() as usize];
        let total: usize = w.iter().sum();
        println!(
            "{st:9} {:6} {:6} {:6} {:4} | {:8} {:8} {:10} {:12}",
            class('A'),
            class('B'),
            class('C'),
            class('D'),
            pct(0.5),
            pct(0.95),
            w[w.len() - 1],
            total
        );
    }
}

/// Print the decoded program of the blob whose file name contains `hash`.
pub fn disasm(dir: &Path, hash: &str) -> Result<()> {
    let path = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.to_string_lossy().contains(hash))
        .ok_or_else(|| anyhow::anyhow!("no blob matching {hash}"))?;
    let bytes = std::fs::read(&path)?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let prog = hamlet_rdna::decode_program(&words)?;
    println!("{} ({} bytes, {} words)", path.display(), bytes.len(), words.len());
    print!("{}", prog.disassemble());
    Ok(())
}

pub fn run(
    dir: &Path,
    json: Option<PathBuf>,
    validate: bool,
    only: Option<String>,
    code_va: Option<u64>,
) -> Result<()> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .filter(|p| {
            only.as_ref()
                .is_none_or(|o| p.to_string_lossy().contains(o.as_str()))
        })
        .collect();
    files.sort();
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<ShaderRow>> = Mutex::new(Vec::with_capacity(files.len()));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = files.get(i) else { break };
                    // A panic in the compiler is itself a finding: record it, keep going.
                    let res = std::panic::catch_unwind(|| census_one(path, validate, code_va));
                    let row = match res {
                        Ok(r) => r,
                        Err(p) => {
                            let msg = p
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                                .unwrap_or_default();
                            let name = path.file_stem().unwrap().to_string_lossy().to_string();
                            Some(ShaderRow {
                                hash: name.split('_').nth(1).unwrap_or("").to_string(),
                                stage: stage_of(&name).to_string(),
                                bytes: 0,
                                decode_ok: false,
                                first_decode_error: None,
                                unsupported_kinds: BTreeMap::new(),
                                compile_ok: Some(false),
                                first_emit_error: Some(format!(
                                    "PANIC {}",
                                    msg.chars().take(100).collect::<String>()
                                )),
                                spirv_val_ok: None,
                                spirv_val_message: None,
                                abi_source: "fixed",
                                spirv_words: None,
                                cfg_class: None,
                            })
                        }
                    };
                    if let Some(r) = row {
                        rows.lock().unwrap().push(r);
                    }
                }
            });
        }
    });
    let mut shaders = rows.into_inner().unwrap();
    shaders.sort_by(|a, b| (&a.stage, &a.hash).cmp(&(&b.stage, &b.hash)));

    let mut report = CompileCensus {
        dir: dir.display().to_string(),
        spirv_val: validate,
        code_va,
        stages: BTreeMap::new(),
        decode_kinds: BTreeMap::new(),
        decode_first_errors: BTreeMap::new(),
        emit_errors: BTreeMap::new(),
        val_errors: BTreeMap::new(),
        shaders: Vec::new(),
    };
    for r in &shaders {
        let t = report.stages.entry(r.stage.clone()).or_default();
        t.total += 1;
        t.decode_ok += usize::from(r.decode_ok);
        if let Some(ok) = r.compile_ok {
            t.compile_attempted += 1;
            t.compile_ok += usize::from(ok);
        }
        t.spirv_val_ok += usize::from(r.spirv_val_ok == Some(true));
        for (k, n) in &r.unsupported_kinds {
            *report.decode_kinds.entry(k.clone()).or_default() += n;
        }
        if let Some(e) = &r.first_decode_error {
            let key = e.split_once(": ").map_or(e.as_str(), |x| x.1).to_string();
            *report
                .decode_first_errors
                .entry(r.stage.clone())
                .or_default()
                .entry(key)
                .or_default() += 1;
        }
        if let Some(e) = &r.first_emit_error {
            *report
                .emit_errors
                .entry(r.stage.clone())
                .or_default()
                .entry(e.clone())
                .or_default() += 1;
        }
        if let Some(m) = &r.spirv_val_message {
            *report.val_errors.entry(m.clone()).or_default() += 1;
        }
    }

    println!("stage     total  decode  compiled/attempted  spirv-val");
    for (s, t) in &report.stages {
        println!(
            "{s:9} {:5}  {:5}   {:5}/{:5}          {:5}",
            t.total, t.decode_ok, t.compile_ok, t.compile_attempted, t.spirv_val_ok
        );
    }
    let top = |m: &BTreeMap<String, usize>, n: usize| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        v.into_iter().take(n).map(|(k, c)| format!("{c:6} {k}")).collect::<Vec<_>>()
    };
    println!("-- decode kinds (instructions, all stages):");
    for l in top(&report.decode_kinds, 60) {
        println!("{l}");
    }
    for (s, m) in &report.emit_errors {
        println!("-- {s} first emit errors (shaders):");
        for l in top(m, 40) {
            println!("{l}");
        }
    }
    println!("-- spirv-val first errors (shaders):");
    for l in top(&report.val_errors, 30) {
        println!("{l}");
    }
    print_cfg_and_size(&shaders);
    report.shaders = shaders;
    if let Some(out) = json {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
        println!("Saved compile census to {}", out.display());
    }
    Ok(())
}
