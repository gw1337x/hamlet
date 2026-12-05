//! Compile every raw shader of a capture directory to SPIR-V and validate it:
//! `corpus_spv <dir> [--no-val] [--only <substring>] [--keep <out.spv>]`.

use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_spv::{SpvError, compile_rdna_to_spirv, validate_spirv};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: corpus_spv <dir>");
    let no_val = args.iter().any(|a| a == "--no-val");
    let only = args
        .iter()
        .position(|a| a == "--only")
        .map(|i| args[i + 1].clone());
    let keep = args
        .iter()
        .position(|a| a == "--keep")
        .map(|i| args[i + 1].clone());
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .filter(|p| {
            only.as_ref()
                .is_none_or(|o| p.to_string_lossy().contains(o.as_str()))
        })
        .collect();
    files.sort();
    let next = AtomicUsize::new(0);
    // stage -> (total, compiled, validated)
    let stats: Mutex<BTreeMap<String, [usize; 3]>> = Mutex::new(BTreeMap::new());
    let errors: Mutex<BTreeMap<String, (usize, String)>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = files.get(i) else { break };
                    let bytes = std::fs::read(path).unwrap();
                    if bytes.starts_with(b"DXBC") {
                        continue;
                    }
                    let name = path.file_name().unwrap().to_string_lossy().to_string();
                    let stage_name = name.split('_').next().unwrap().to_string();
                    let stage = match stage_name.as_str() {
                        "Vertex" => ShaderStage::Vertex,
                        "Pixel" => ShaderStage::Pixel,
                        _ => ShaderStage::Compute,
                    };
                    let words: Vec<u32> = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect();
                    let opts = CompileOptions {
                        abi: Some(ShaderAbi::from_pgm_rsrc(stage, 0, 16 << 1, false)),
                        use_page_table: true,
                        ..Default::default()
                    };
                    let mut row = [1usize, 0, 0];
                    let mut err: Option<String> = None;
                    match compile_rdna_to_spirv(&words, &opts) {
                        Ok(c) => {
                            row[1] = 1;
                            if let Some(out) = &keep {
                                let b: Vec<u8> =
                                    c.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                                std::fs::write(out, b).unwrap();
                            }
                            if no_val {
                                row[2] = 1;
                            } else {
                                match validate_spirv(&c.spirv) {
                                    Ok(()) => row[2] = 1,
                                    Err(e) => {
                                        let msg = format!("{e}");
                                        let line = msg
                                            .lines()
                                            .find(|l| l.contains("error"))
                                            .unwrap_or("?")
                                            .to_string();
                                        err = Some(format!("VAL {}", &line[..line.len().min(150)]));
                                    }
                                }
                            }
                        }
                        Err(SpvError::UnimplementedInstruction { inst, .. }) => {
                            let key: String = inst
                                .split([',', '}'])
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(60)
                                .collect();
                            err = Some(format!("UNIMPL {key}"));
                        }
                        Err(e) => err = Some(format!("OTHER {e}").chars().take(120).collect()),
                    }
                    {
                        let mut s = stats.lock().unwrap();
                        let e = s.entry(stage_name).or_default();
                        for k in 0..3 {
                            e[k] += row[k];
                        }
                    }
                    if let Some(e) = err {
                        let mut m = errors.lock().unwrap();
                        let slot = m.entry(e).or_insert((0, name));
                        slot.0 += 1;
                    }
                }
            });
        }
    });
    let stats = stats.into_inner().unwrap();
    let mut tot = [0usize; 3];
    for (stage, r) in &stats {
        println!(
            "{stage:8} total {:5} compiled {:5} validated {:5}",
            r[0], r[1], r[2]
        );
        for k in 0..3 {
            tot[k] += r[k];
        }
    }
    println!(
        "ALL      total {:5} compiled {:5} validated {:5}",
        tot[0], tot[1], tot[2]
    );
    let mut v: Vec<_> = errors.into_inner().unwrap().into_iter().collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1.0));
    for (e, (n, first)) in v {
        println!("{n:5} {e}   [{first}]");
    }
}
