use anyhow::{Context, Result, bail};
use hamlet_d3d12x::capture::{CapturedStage, ShaderCaptureSink};
use hamlet_hle::{ThunkRegistry, boot_pe_image};
use hamlet_pe::{PeImage, fssm::scan_embedded_dxbc};
use std::path::PathBuf;

mod compile_census;
mod llpc_bench;

/// Counts Hamlet's Rust heap for the memory census (m6 p3h).
#[global_allocator]
static ALLOC: hamlet_d3d12x::sys::CountingAlloc = hamlet_d3d12x::sys::CountingAlloc;

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        println!(
            "Usage:\n  hamlet-cli inspect <pe-file> [--json <report.json>]\n  hamlet-cli scan-shaders <dir-or-bin> [--json <report.json>]\n  hamlet-cli scan-embedded <file> [--json <report.json>]\n  hamlet-cli compile-shaders <dir> [--json <report.json>] [--no-val] [--only <substr>] [--code-va <hex>] [--disasm <hash>]\n  hamlet-cli warm <cache-dir> [--seed <cache-dir>]... [--shaders <dump-dir>]... [--workers <n>] [--dry-run] [--verbose] [--json <report.json>]\n  hamlet-cli boot <pe-file> [--timeout <secs>] [--vulkan] [--dump-shaders <dir>] [--report <json>] [--d3d12-report <json>]"
        );
        return Ok(());
    }

    let json_out = flag_val(&args, "--json").map(PathBuf::from);

    match args[1].as_str() {
        "inspect" => {
            let path = PathBuf::from(&args[2]);
            let bytes =
                std::fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
            let pe = PeImage::parse(&bytes)?;
            let reg = ThunkRegistry::new();
            let audit = reg.audit_pe(&pe);

            println!("=== Hamlet PE32+ Import Audit ===");
            println!(
                "  ImageBase=0x{:x}, EntryRVA=0x{:x}, SizeOfImage={} MiB, Sections={}, Relocs={}, .pdata={}",
                pe.image_base,
                pe.entry_point_rva,
                pe.size_of_image / (1024 * 1024),
                pe.sections.len(),
                pe.relocations.len(),
                pe.exception_entries_count
            );
            println!(
                "  Imports: {} symbols across {} DLLs | HostPassThrough={}, D3D12X={}, GDKX={}, Unresolved={}",
                audit.total_symbols,
                audit.total_dlls,
                audit.host_passthrough,
                audit.hamlet_d3d12x,
                audit.hamlet_gdkx,
                audit.unresolved
            );
            for (dll, stats) in &audit.per_dll {
                if stats.unresolved > 0 || stats.hamlet_d3d12x > 0 || stats.hamlet_gdkx > 0 {
                    println!(
                        "    {dll:<32} total={:<4} host={:<4} d3d12x={:<3} gdkx={:<3} unresolved={}",
                        stats.total,
                        stats.host_passthrough,
                        stats.hamlet_d3d12x,
                        stats.hamlet_gdkx,
                        stats.unresolved
                    );
                }
            }
            if let Some(out) = json_out {
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out, serde_json::to_string_pretty(&audit)?)?;
                println!("  Saved JSON audit to {}", out.display());
            }
        }
        "scan-shaders" => {
            let path = PathBuf::from(&args[2]);
            let sink = ShaderCaptureSink::new(None);
            if path.is_file() {
                let bytes = std::fs::read(&path)?;
                sink.capture(CapturedStage::Unknown, &bytes);
            } else if path.is_dir() {
                for entry in std::fs::read_dir(&path)? {
                    let p = entry?.path();
                    if p.is_file() {
                        if let Ok(bytes) = std::fs::read(&p) {
                            sink.capture(CapturedStage::Unknown, &bytes);
                        }
                    }
                }
            } else {
                bail!("path does not exist: {}", path.display());
            }
            let report = sink.report();
            let decoded: usize = report.decoded_family_histogram.values().sum();
            let unsupported: usize = report.unsupported_opcode_histogram.values().sum();
            let total_insts = decoded + unsupported;
            let pct = if total_insts > 0 {
                (decoded as f64 / total_insts as f64) * 100.0
            } else {
                0.0
            };
            let fssm_count: usize = report.shaders.iter().map(|s| s.fssm_stages.len()).sum();
            println!(
                "Scanned {} shader blobs ({} unique, {} FSSM stages) | FourCCs: {:?}",
                report.total_submissions, report.unique_shaders, fssm_count, report.fourcc_histogram
            );
            println!(
                "  RDNA2 Census: {decoded}/{total_insts} decoded ({pct:.2}%) | families={:?} | unsupported={:?}",
                report.decoded_family_histogram, report.unsupported_opcode_histogram
            );
            if let Some(out) = json_out {
                sink.write_report(&out)?;
                println!("Saved shader scan report to {}", out.display());
            }
        }
        "scan-embedded" => {
            let path = PathBuf::from(&args[2]);
            let bytes =
                std::fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
            let blobs = scan_embedded_dxbc(&bytes);
            let sink = ShaderCaptureSink::new(None);
            for b in &blobs {
                sink.capture(CapturedStage::Unknown, b);
            }
            let report = sink.report();
            let decoded: usize = report.decoded_family_histogram.values().sum();
            let unsupported: usize = report.unsupported_opcode_histogram.values().sum();
            let total_insts = decoded + unsupported;
            let pct = if total_insts > 0 {
                (decoded as f64 / total_insts as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "Embedded DXBC scan: {} blobs ({} unique) | FourCCs: {:?}",
                blobs.len(),
                report.unique_shaders,
                report.fourcc_histogram
            );
            println!(
                "  RDNA2 ISA census: decoded={decoded}, unsupported={unsupported} ({pct:.2}% coverage)"
            );
            if !report.unsupported_opcode_histogram.is_empty() {
                let mut top: Vec<_> = report.unsupported_opcode_histogram.iter().collect();
                top.sort_by(|a, b| b.1.cmp(a.1));
                println!("  Top unsupported opcodes: {:?}", &top[..top.len().min(15)]);
            }
            if let Some(out) = json_out {
                sink.write_report(&out)?;
                println!("Saved embedded shader census report to {}", out.display());
            }
        }
        "compile-shaders" => {
            let path = PathBuf::from(&args[2]);
            if !path.is_dir() {
                bail!("not a directory: {}", path.display());
            }
            if let Some(hash) = flag_val(&args, "--disasm") {
                compile_census::disasm(&path, &hash)?;
                return Ok(());
            }
            let validate = !args.iter().any(|a| a == "--no-val");
            let code_va = flag_val(&args, "--code-va")
                .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
            compile_census::run(&path, json_out, validate, flag_val(&args, "--only"), code_va)?;
        }
        "llpc-bench" => {
            let path = PathBuf::from(&args[2]);
            let top = flag_val(&args, "--top").and_then(|s| s.parse().ok()).unwrap_or(12);
            let stage = flag_val(&args, "--stage").unwrap_or_else(|| "Compute".to_string());
            let max_words = flag_val(&args, "--max-words").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
            llpc_bench::run(&path, top, &stage, max_words, json_out)?;
        }
        "warm" => {
            // Offline pipeline warm-up (m6 p3g): see `hamlet_d3d12x::warm`.
            let all = |name: &str| -> Vec<PathBuf> { args.windows(2).filter(|w| w[0] == name).map(|w| PathBuf::from(&w[1])).collect() };
            let opts = hamlet_d3d12x::warm::WarmOptions {
                cache_root: PathBuf::from(&args[2]),
                seeds: all("--seed"),
                shader_dirs: all("--shaders"),
                workers: flag_val(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(hamlet_d3d12x::warm::DEFAULT_WORKERS).clamp(1, 32),
                dry_run: args.iter().any(|a| a == "--dry-run"),
                verbose: args.iter().any(|a| a == "--verbose"),
            };
            let report = hamlet_d3d12x::warm::run(&opts)?;
            for e in report.errors.iter().take(20) {
                println!("[warm] error: {e}");
            }
            for s in &report.slowest {
                println!("[warm] slow: {s}");
            }
            if let Some(out) = json_out {
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
                println!("[warm] report saved to {}", out.display());
            }
        }
        "boot" => {
            let path = PathBuf::from(&args[2]);
            let timeout = flag_val(&args, "--timeout")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(15);
            let init_vk = args.iter().any(|a| a == "--vulkan");
            let dump_dir = flag_val(&args, "--dump-shaders").map(PathBuf::from);
            let report_path = flag_val(&args, "--report").map(PathBuf::from);
            let d3d12_report_path = flag_val(&args, "--d3d12-report").map(PathBuf::from);

            hamlet_d3d12x::exports::init_global_runtime(init_vk, dump_dir)?;
            if let Some(vk) = hamlet_d3d12x::global_runtime_opt().and_then(|rt| rt.vk.as_ref()) {
                println!(
                    "[Hamlet Boot] Vulkan 1.4 runtime on {} (presentation={}, validation {})",
                    vk.caps.device_name,
                    vk.presentation_enabled,
                    if hamlet_vk::validation_enabled() { "on" } else { "OFF (HAMLET_VALIDATION=0)" }
                );
            }
            let reg = ThunkRegistry::new();
            boot_pe_image(&path, &reg, timeout, report_path, d3d12_report_path)?;
        }
        other => bail!("unknown command '{other}'"),
    }

    Ok(())
}
