//! `hamlet-cli warm <cache-dir>` (m6 phase 3G): build every recorded pipeline offline.
//!
//! Inputs, all under `<cache-dir>\v1` (and the same of every `--seed <dir>`):
//!
//! * `pipelines.bin`: the pipeline recipes of earlier runs ([`crate::recipes`], version 2);
//! * `spirv\*.pack`: the SPIR-V packs of earlier runs, of any compiler build. Only their
//!   **keys** are read: a compute key is the whole compile key of a compute program (code
//!   hash, dispatch registers, code VA), so compute pipelines of runs made before the recipe
//!   log existed are rebuilt from them;
//! * `code\<hash>.bin`: native code of recorded programs; `--shaders <dir>` adds a
//!   `--dump-shaders` directory (`<Stage>_<hash>.bin`) for programs recorded without their code;
//! * `recipes.bin`: the key log; a seed's keys are appended to the cache's own.
//!
//! Each program is compiled with this build's compiler unless the pack of this build already
//! holds it (so a compiler change regenerates the SPIR-V here, not in the title's loading
//! screen), then built on the GPU driver through [`hamlet_vk::warm::Warmer`] into
//! `pipeline_cache.bin`. `--workers N` threads (default 6) each hold one program at a time.
//!
//! **The warm-up must run with the same device-affecting environment as the runs it is for.**
//! Measured in m6 p3g (`r1`): a cache built without `HAMLET_GPU_MARKERS=1` was not used by a
//! run with it (the variable enables `VK_EXT_device_fault`; the 1.6M-word compute pipelines
//! took 44 to 52 s again), although the SPIR-V was byte-identical.
//! The cache file is saved every minute and at the end, so an interrupted warm-up keeps what
//! it built.

use crate::gpu::{self, ComputeRegs, ComputeSpirv, ProgramSpirv};
use crate::recipes::{self, ComputeRecipe, GraphicsRecipe, PipelineRecipes, Variant};
use crate::spirv_disk;
use anyhow::{Context, Result, bail};
use hamlet_vk::warm::{WarmJob, Warmer};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Default worker threads (each compiles and builds one program at a time).
pub const DEFAULT_WORKERS: usize = 6;

#[derive(Debug, Clone)]
pub struct WarmOptions {
    /// Cache root (`HAMLET_CACHE_DIR` of the runs to warm).
    pub cache_root: PathBuf,
    /// Cache roots of earlier phases to take recipes, pack keys and code from.
    pub seeds: Vec<PathBuf>,
    /// `--dump-shaders` directories with `<Stage>_<hash>.bin` blobs.
    pub shader_dirs: Vec<PathBuf>,
    pub workers: usize,
    /// List what would be built and stop.
    pub dry_run: bool,
    /// Print every program that took a second or more.
    pub verbose: bool,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct WarmReport {
    pub device: String,
    pub compiler_id: String,
    pub sparse_va: bool,
    pub workers: usize,
    pub compute_programs: usize,
    pub graphics_programs: usize,
    pub graphics_variants: usize,
    /// Graphics/mesh programs with no recorded render-pass variants yet.
    pub no_variants: usize,
    /// Graphics/mesh SPIR-V-only jobs warmed into `v1/spirv/*.pack` (no `VkPipeline` built).
    pub spirv_only: usize,
    /// Redundant graphics variants collapsed by canonical EDS dedup.
    pub eds_deduped: usize,
    /// Programs whose code was found nowhere.
    pub missing_code: usize,
    pub spirv_from_pack: u64,
    pub spirv_compiled: u64,
    pub spirv_failed: u64,
    pub pipelines_built: u64,
    pub pipelines_failed: u64,
    /// Sum over workers.
    pub compile_seconds: f64,
    pub module_seconds: f64,
    pub create_seconds: f64,
    pub wall_seconds: f64,
    pub cache_bytes_before: usize,
    pub cache_bytes_after: usize,
    pub slowest: Vec<String>,
    pub errors: Vec<String>,
}

/// Where the code of a program hash can be read from.
#[derive(Default)]
struct CodeIndex {
    by_hash: HashMap<u64, PathBuf>,
}

impl CodeIndex {
    /// `<hash>.bin` (a cache `code` directory) or `<Stage>_<hash>.bin` (a shader dump).
    fn add_dir(&mut self, dir: &Path) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_none_or(|x| x != "bin") {
                continue;
            }
            let Some(stem) = p.file_stem().map(|s| s.to_string_lossy().to_string()) else { continue };
            let hex = stem.rsplit('_').next().unwrap_or("");
            if hex.len() == 16 {
                if let Ok(h) = u64::from_str_radix(hex, 16) {
                    self.by_hash.entry(h).or_insert(p);
                }
            }
        }
    }

    /// The code of `hash`, checked against the hash (a stale or foreign file is refused).
    fn read(&self, hash: u64) -> Option<Vec<u8>> {
        let b = std::fs::read(self.by_hash.get(&hash)?).ok()?;
        (gpu::fnv1a64(&b) == hash).then_some(b)
    }
}

enum Job {
    Compute(ComputeRecipe),
    Graphics(GraphicsRecipe, Vec<Variant>),
}

impl Job {
    fn label(&self) -> String {
        match self {
            Job::Compute(c) => format!("CS {:016x} {}x{}x{} wave{}", c.cs_hash, c.threads[0], c.threads[1], c.threads[2], if c.wave32 { 32 } else { 64 }),
            Job::Graphics(g, v) if v.is_empty() => format!("{} {:016x}/{:016x} spirv-only", if g.mesh { "MS" } else { "VS" }, g.vs_hash, g.ps_hash),
            Job::Graphics(g, v) => format!("{} {:016x}/{:016x} x{}", if g.mesh { "MS" } else { "VS" }, g.vs_hash, g.ps_hash, v.len()),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct JobStats {
    no_variants: usize,
    spirv_only: usize,
    eds_deduped: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct EdsDedupKey {
    disk_key: spirv_disk::Key,
    state: hamlet_vk::GraphicsState,
    colors: Vec<i32>,
    depth: i32,
    rect_list: bool,
    topology: i32,
}

/// Build the offline warm job list from `all`.
///
/// When `eds_on` is `true`, graphics/mesh variants are deduplicated across programs by canonical
/// EDS key (`graphics_disk_key` — covering mesh, code hashes, `getpc` VAs, `ngg_rsrc`, and PS
/// compile salt — plus `canonical_eds_state`, colors, depth, `rect_list`, and canonical topology).
/// Graphics/mesh programs with no recorded variants are still emitted once per distinct SPIR-V
/// disk key as SPIR-V-only jobs so their RDNA -> SPIR-V translation is warmed into `v1/spirv/*.pack`.
fn build_jobs(all: &PipelineRecipes, eds_on: bool) -> (Vec<Job>, JobStats) {
    let mut jobs: Vec<Job> = all.computes.iter().map(|c| Job::Compute(*c)).collect();
    let mut stats = JobStats::default();
    let mut seen_eds: HashSet<EdsDedupKey> = HashSet::new();
    let mut spirv_covered: HashSet<spirv_disk::Key> = HashSet::new();
    let mut prog_keys: Vec<u64> = all.programs.keys().copied().collect();
    prog_keys.sort_unstable();

    let mut without_variants: Vec<GraphicsRecipe> = Vec::new();
    for k in prog_keys {
        let Some(g) = all.programs.get(&k) else { continue };
        match all.variants.get(&k) {
            Some(v) if !v.is_empty() => {
                let disk_key = graphics_disk_key(g);
                if eds_on {
                    let cstate = hamlet_vk::pipeline::canonical_eds_state(&g.state);
                    let mut uniq = Vec::with_capacity(v.len());
                    for var in v {
                        let topo = if g.mesh || var.rect_list {
                            hamlet_vk::ash::vk::PrimitiveTopology::TRIANGLE_LIST
                        } else {
                            hamlet_vk::pipeline::canonical_topology(hamlet_vk::ash::vk::PrimitiveTopology::from_raw(var.topology))
                        };
                        let eds_key = EdsDedupKey {
                            disk_key,
                            state: cstate,
                            colors: var.colors.clone(),
                            depth: var.depth,
                            rect_list: var.rect_list,
                            topology: topo.as_raw(),
                        };
                        if seen_eds.insert(eds_key) {
                            uniq.push(var.clone());
                        } else {
                            stats.eds_deduped += 1;
                        }
                    }
                    if !uniq.is_empty() {
                        spirv_covered.insert(disk_key);
                        jobs.push(Job::Graphics(*g, uniq));
                    } else if spirv_covered.insert(disk_key) {
                        stats.spirv_only += 1;
                        jobs.push(Job::Graphics(*g, Vec::new()));
                    }
                } else {
                    spirv_covered.insert(disk_key);
                    jobs.push(Job::Graphics(*g, v.clone()));
                }
            }
            _ => {
                stats.no_variants += 1;
                without_variants.push(*g);
            }
        }
    }
    for g in without_variants {
        if spirv_covered.insert(graphics_disk_key(&g)) {
            stats.spirv_only += 1;
            jobs.push(Job::Graphics(g, Vec::new()));
        }
    }
    (jobs, stats)
}

fn compute_disk_key(c: &ComputeRecipe) -> spirv_disk::Key {
    (
        spirv_disk::KIND_COMPUTE,
        [
            c.cs_hash,
            ((c.rsrc1 as u64) << 32) | c.rsrc2 as u64,
            c.threads[0] as u64 | (c.threads[1] as u64) << 21 | (c.threads[2] as u64) << 42 | (c.wave32 as u64) << 63,
            c.code_va,
        ],
    )
}

fn graphics_disk_key(g: &GraphicsRecipe) -> spirv_disk::Key {
    let kind = if g.mesh { spirv_disk::KIND_MESH } else { spirv_disk::KIND_GRAPHICS };
    let word = |va: u64, rsrc: u32| if g.mesh { va ^ ((rsrc as u64) << 32) } else { va };
    let salt = gpu::ps_compile_salt(g.ps_input_ena, g.ps_wave32, g.ps_col_format, g.ps_mask_export);
    (kind, [g.vs_hash, g.ps_hash, word(g.vs_va, g.ngg_rsrc.0), word(g.ps_va, g.ngg_rsrc.1) ^ salt])
}

#[derive(Default)]
struct Totals {
    from_pack: AtomicU64,
    compiled: AtomicU64,
    spirv_failed: AtomicU64,
    built: AtomicU64,
    failed: AtomicU64,
    compile_us: AtomicU64,
    module_us: AtomicU64,
    create_us: AtomicU64,
    done: AtomicUsize,
}

/// Resolve the effective compute recipe (applying single-width EXEC code signature override
/// if the shader code disagrees with the recorded packet flag) and return its SPIR-V and
/// subgroup size.
fn compute_spirv(
    c: &ComputeRecipe,
    code: &CodeIndex,
    t: &Totals,
    sparse_va: bool,
    pack_id: u64,
) -> Result<(ComputeRecipe, ComputeSpirv), String> {
    let mut eff = *c;
    let mut loaded_cs: Option<Vec<u8>> = None;
    if let Some(cs) = code.read(c.cs_hash) {
        let mut regs: ComputeRegs = c.regs();
        if let Some((old_w32, b32, b64)) = regs.resolve_wave32_with_code(&cs) {
            eff.wave32 = regs.wave32;
            println!(
                "[warm] compute wave override cs={:016x}: packet=wave{} -> code=wave{} (exec_b32={b32} exec_b64={b64})",
                c.cs_hash,
                if old_w32 { 32 } else { 64 },
                if eff.wave32 { 32 } else { 64 },
            );
        }
        loaded_cs = Some(cs);
    }
    let key = compute_disk_key(&eff);
    // `HAMLET_PIXEL_PRINTF`: the probed shader skips the pack (read and write).
    let probed = crate::native_compile::is_probe_hash(eff.cs_hash);
    let hit = if probed { None } else { spirv_disk::lookup_for_compiler_id(pack_id, &key) };
    if let Some(e) = hit {
        t.from_pack.fetch_add(1, Ordering::Relaxed);
        return e.and_then(spirv_disk::Record::into_compute).map(|c| (eff, c));
    }
    let cs = loaded_cs.ok_or_else(|| "code not found".to_string())?;
    let regs: ComputeRegs = eff.regs();
    let t0 = Instant::now();
    let r = crate::native_compile::compile_native_compute_spirv(
        &cs,
        &regs,
        (eff.code_va != 0).then_some(eff.code_va),
        Some(sparse_va),
    );
    t.compile_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    t.compiled.fetch_add(1, Ordering::Relaxed);
    if !probed {
        spirv_disk::store_for_compiler_id(pack_id, key, &r.as_ref().map(spirv_disk::Record::of_compute).map_err(|e| e.clone()));
    }
    r.map(|c| (eff, c))
}

/// SPIR-V pair of a graphics / mesh program, like [`compute_spirv`].
fn graphics_spirv(
    g: &GraphicsRecipe,
    code: &CodeIndex,
    t: &Totals,
    sparse_va: bool,
    pack_id: u64,
) -> Result<ProgramSpirv, String> {
    let key = graphics_disk_key(g);
    let probed = crate::native_compile::is_probe_hash(g.vs_hash) || crate::native_compile::is_probe_hash(g.ps_hash);
    let hit = if probed { None } else { spirv_disk::lookup_for_compiler_id(pack_id, &key) };
    if let Some(e) = hit {
        t.from_pack.fetch_add(1, Ordering::Relaxed);
        return e.and_then(spirv_disk::Record::into_program);
    }
    let vs = code.read(g.vs_hash).ok_or_else(|| "VS code not found".to_string())?;
    let ps = if g.ps_hash == 0 { Vec::new() } else { code.read(g.ps_hash).ok_or_else(|| "PS code not found".to_string())? };
    let va = |v: u64| (v != 0).then_some(v);
    let t0 = Instant::now();
    let r = gpu::compile_program_spirv(
        &vs,
        &ps,
        g.mesh,
        g.ngg_rsrc,
        va(g.vs_va),
        va(g.ps_va),
        g.ps_input_ena,
        g.ps_wave32,
        g.ps_col_format,
        g.ps_mask_export,
        Some(sparse_va),
    );
    t.compile_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    t.compiled.fetch_add(1, Ordering::Relaxed);
    if !probed {
        spirv_disk::store_for_compiler_id(pack_id, key, &r.as_ref().map(spirv_disk::Record::of_program).map_err(|e| e.clone()));
    }
    r
}

/// Append the keys of `seed`'s `recipes.bin` that `root`'s does not hold; returns how many.
fn merge_key_log(root_v1: &Path, seed_v1: &Path) -> usize {
    use std::io::Write;
    let Some(theirs) = std::fs::read(seed_v1.join("recipes.bin")).ok().and_then(|b| recipes::decode(&b)) else { return 0 };
    let mine_path = root_v1.join("recipes.bin");
    let mine = std::fs::read(&mine_path).ok().and_then(|b| recipes::decode(&b));
    let known: HashSet<u64> = mine.iter().flatten().copied().collect();
    let new: Vec<u64> = theirs.into_iter().filter(|k| !known.contains(k)).collect::<HashSet<_>>().into_iter().collect();
    if new.is_empty() {
        return 0;
    }
    let file = if mine.is_some() {
        std::fs::OpenOptions::new().append(true).open(&mine_path)
    } else {
        std::fs::File::create(&mine_path).and_then(|mut f| f.write_all(b"HMLTRCP1").map(|_| f))
    };
    let Ok(mut f) = file else { return 0 };
    let bytes: Vec<u8> = new.iter().flat_map(|k| k.to_le_bytes()).collect();
    if f.write_all(&bytes).is_err() { 0 } else { new.len() }
}

/// Collect the programs to build: the cache's own recipes and those of the seeds.
fn gather(opts: &WarmOptions) -> Result<(PipelineRecipes, CodeIndex, Vec<String>)> {
    let root_v1 = opts.cache_root.join("v1");
    std::fs::create_dir_all(root_v1.join("code"))?;
    let mut notes = Vec::new();
    let mut code = CodeIndex::default();
    code.add_dir(&root_v1.join("code"));
    let mut all = PipelineRecipes::default();
    let mut compute_seen: HashSet<ComputeRecipe> = HashSet::new();
    let mut roots = vec![opts.cache_root.clone()];
    roots.extend(opts.seeds.iter().cloned());
    for (i, r) in roots.iter().enumerate() {
        let v1 = r.join("v1");
        if i > 0 {
            code.add_dir(&v1.join("code"));
            let n = merge_key_log(&root_v1, &v1);
            notes.push(format!("seed {}: {n} recipe keys appended to recipes.bin", r.display()));
        }
        if let Some((rec, _)) = std::fs::read(v1.join("pipelines.bin")).ok().and_then(|b| recipes::decode_pipelines(&b)) {
            notes.push(format!("{}: pipelines.bin has {} compute, {} graphics programs, {} variants", r.display(), rec.computes.len(), rec.programs.len(), rec.variant_count()));
            compute_seen.extend(rec.computes.iter().copied());
            all.merge(&rec);
            // Preserve non-default PS metadata records (types 4/5/6) from seeds when an earlier
            // `pipelines.bin` held the same program key without them.
            for (k, p) in &rec.programs {
                if let Some(dst) = all.programs.get_mut(k) {
                    if dst.ps_input_ena == 0 && p.ps_input_ena != 0 {
                        dst.ps_input_ena = p.ps_input_ena;
                    }
                    if dst.ps_wave32.is_none() && p.ps_wave32.is_some() {
                        dst.ps_wave32 = p.ps_wave32;
                    }
                    if dst.ps_col_format == 0 && p.ps_col_format != 0 {
                        dst.ps_col_format = p.ps_col_format;
                    }
                    if !dst.ps_mask_export && p.ps_mask_export {
                        dst.ps_mask_export = true;
                    }
                }
            }
        }
        // Compute keys of every pack, whatever compiler build wrote it.
        let mut from_packs = 0usize;
        if let Ok(rd) = std::fs::read_dir(v1.join("spirv")) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_none_or(|x| x != "pack") {
                    continue;
                }
                let Some((keys, _)) = spirv_disk::scan_keys(&p) else { continue };
                for ((kind, k), ok, _, _) in keys {
                    if kind == spirv_disk::KIND_COMPUTE && ok {
                        let c = ComputeRecipe::from_disk_key(&k);
                        if compute_seen.insert(c) {
                            all.computes.push(c);
                            from_packs += 1;
                        }
                    }
                }
            }
        }
        notes.push(format!("{}: {from_packs} more compute programs from SPIR-V pack keys", r.display()));
    }
    for d in &opts.shader_dirs {
        code.add_dir(d);
    }
    // Keep the merged recipes (and the code they need) in the cache being warmed, so the next
    // run starts the recorded variants at PSO creation.
    let (mine, file) = recipes::open_pipelines(&root_v1.join("pipelines.bin"));
    if let Some(mut f) = file {
        use std::io::Write;
        let mut added = 0usize;
        let have: HashSet<ComputeRecipe> = mine.computes.iter().copied().collect();
        for c in all.computes.iter().filter(|c| !have.contains(c)) {
            added += usize::from(f.write_all(&recipes::encode_compute(c)).is_ok());
        }
        let write_ps_meta = |f: &mut std::fs::File, g: &GraphicsRecipe, existing: Option<&GraphicsRecipe>| -> usize {
            let mut n = 0usize;
            if g.ps_input_ena != 0 && existing.is_none_or(|e| e.ps_input_ena != g.ps_input_ena) {
                n += usize::from(f.write_all(&recipes::encode_ps_input(g.key, g.ps_input_ena)).is_ok());
            }
            if let Some(w32) = g.ps_wave32
                && existing.is_none_or(|e| e.ps_wave32 != Some(w32))
            {
                n += usize::from(f.write_all(&recipes::encode_ps_wave32(g.key, w32)).is_ok());
            }
            if (g.ps_col_format != 0 || g.ps_mask_export)
                && existing.is_none_or(|e| e.ps_col_format != g.ps_col_format || e.ps_mask_export != g.ps_mask_export)
            {
                n += usize::from(
                    f.write_all(&recipes::encode_ps_export_meta(g.key, g.ps_col_format, g.ps_mask_export)).is_ok(),
                );
            }
            n
        };
        for g in all.programs.values() {
            let existing = mine.programs.get(&g.key);
            if existing.is_none() {
                added += usize::from(f.write_all(&recipes::encode_program(g)).is_ok());
            }
            added += write_ps_meta(&mut f, g, existing);
        }
        for (k, vs) in &all.variants {
            for v in vs.iter().filter(|v| !mine.variants.get(k).is_some_and(|m| m.contains(v))) {
                added += usize::from(f.write_all(&recipes::encode_variant(*k, v)).is_ok());
            }
        }
        notes.push(format!("{added} records added to {}", root_v1.join("pipelines.bin").display()));
    }
    let code_dir = root_v1.join("code");
    let mut copied = 0usize;
    let mut wanted: Vec<u64> = all.computes.iter().map(|c| c.cs_hash).collect();
    wanted.extend(all.programs.values().flat_map(|g| [g.vs_hash, g.ps_hash]));
    for h in wanted {
        if h != 0 && !code_dir.join(format!("{h:016x}.bin")).exists() {
            if let Some(b) = code.read(h) {
                recipes::store_code(&code_dir, h, &b);
                copied += 1;
            }
        }
    }
    notes.push(format!("{copied} code blobs copied into {}", code_dir.display()));
    Ok((all, code, notes))
}

/// Run the warm-up. `HAMLET_CACHE_DIR` is set to `opts.cache_root` for the process (the pack
/// and the pipeline cache resolve their paths from it).
pub fn run(opts: &WarmOptions) -> Result<WarmReport> {
    if !opts.cache_root.is_absolute() {
        bail!("cache directory must be an absolute path: {}", opts.cache_root.display());
    }
    // SAFETY: called from `main` before any other thread exists.
    unsafe { std::env::set_var("HAMLET_CACHE_DIR", &opts.cache_root) };
    let t_wall = Instant::now();
    let (all, code, notes) = gather(opts)?;
    for n in &notes {
        println!("[warm] {n}");
    }
    // Initialize `Warmer` (and thus `VkContext`) BEFORE querying `eds_enabled()`, because
    // `EDS_ENABLED` defaults to `false` until device creation sets it.
    let warmer = if opts.dry_run {
        None
    } else {
        let cache_file = hamlet_vk::compile_pool::cache_dir()
            .context("disk caches are off (HAMLET_PIPELINE_CACHE=0)")?
            .join("pipeline_cache.bin");
        Some(Warmer::new(&cache_file)?)
    };
    let eds_on = if warmer.is_some() {
        hamlet_vk::pipeline::eds_enabled()
    } else {
        !std::env::var("HAMLET_EDS").is_ok_and(|v| v == "0")
    };
    // Synchronize compiler sparse VA mode across ALL `hamlet-warm-*` worker threads and
    // `spirv_disk` BEFORE building/reading any SPIR-V packs or pipelines, using the exact same
    // canonical `VkContext::resolve_sparse_va_mode` predicate as `D3D12XRuntime` and `VkPageTable`.
    // The Wave32 Narrowing compute capability is snapshotted the same way (it feeds
    // `codegen_variant()` bit 7, hence the pack id).
    let (sparse_va, narrow_cap) = if let Some(ref w) = warmer {
        (w.sparse_va_active(), w.compute_subgroup32_supported())
    } else {
        // Dry-run: query a lightweight headless `VkContext` so device sparse VA capability is
        // checked identically (falling back to `false` only if no Vulkan device is available).
        hamlet_vk::VkContext::new(&hamlet_vk::VkConfig {
            app_name: "Hamlet-Warm-DryRun".into(),
            enable_validation: false,
            enable_sync_validation: false,
            enable_presentation: false,
            ..Default::default()
        })
        .ok()
        .map_or((false, false), |vk| {
            let sparse = vk.resolve_sparse_va_mode(
                hamlet_vk::sparse_va_enabled(),
                hamlet_vk::VramMirrorPool::env_enabled(),
            );
            (sparse, vk.caps.supports_required_subgroup32(hamlet_vk::ash::vk::ShaderStageFlags::COMPUTE))
        })
    };
    hamlet_spv::set_sparse_va_runtime_mode(Some(sparse_va));
    crate::vk_bridge::sync_narrow_wave32_capability(narrow_cap);
    let pack_id = spirv_disk::compiler_id_for_variant(hamlet_spv::codegen_variant_for_sparse_va(sparse_va));
    let (mut jobs, job_stats) = build_jobs(&all, eds_on);
    if job_stats.eds_deduped > 0 {
        println!("[warm] EDS dedup collapsed {} redundant graphics variants", job_stats.eds_deduped);
    }
    // Largest code first: the long builds start early and the tail is short work.
    let size = |j: &Job| match j {
        Job::Compute(c) => code.by_hash.get(&c.cs_hash).and_then(|p| p.metadata().ok()).map_or(0, |m| m.len()),
        Job::Graphics(g, _) => code.by_hash.get(&g.vs_hash).and_then(|p| p.metadata().ok()).map_or(0, |m| m.len()),
    };
    if let Ok(filt) = std::env::var("HAMLET_WARM_FILTER") {
        let needles: Vec<String> = filt.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
        if !needles.is_empty() {
            jobs.retain(|j| {
                let lbl = j.label().to_ascii_lowercase();
                needles.iter().any(|n| lbl.contains(n))
            });
            println!("[warm] HAMLET_WARM_FILTER matched {} job(s)", jobs.len());
        }
    }
    jobs.sort_by_key(|j| std::cmp::Reverse(size(j)));
    let mut report = WarmReport {
        compiler_id: format!("{pack_id:016x}"),
        sparse_va,
        workers: opts.workers,
        compute_programs: all.computes.len(),
        graphics_programs: all.programs.len(),
        graphics_variants: all.variant_count(),
        no_variants: job_stats.no_variants,
        spirv_only: job_stats.spirv_only,
        eds_deduped: job_stats.eds_deduped,
        ..Default::default()
    };
    println!(
        "[warm] {} compute programs, {} graphics programs with {} variants ({} without a recorded pass, {} SPIR-V-only jobs, {} EDS-deduped), eds={}, sparse_va={}, compiler {}",
        report.compute_programs,
        report.graphics_programs,
        report.graphics_variants,
        report.no_variants,
        report.spirv_only,
        report.eds_deduped,
        eds_on,
        report.sparse_va,
        report.compiler_id
    );
    if opts.dry_run {
        report.wall_seconds = t_wall.elapsed().as_secs_f64();
        return Ok(report);
    }
    let Some(warmer) = warmer else {
        bail!("warmer unavailable");
    };
    report.device = warmer.device_name().to_string();
    report.cache_bytes_before = warmer.loaded_bytes;
    println!("[warm] device {}; pipeline cache {} KiB loaded; {} workers", report.device, warmer.loaded_bytes >> 10, opts.workers);

    let totals = Totals::default();
    let next = AtomicUsize::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let slow: Mutex<Vec<(f64, String)>> = Mutex::new(Vec::new());
    let missing = AtomicUsize::new(0);
    let finished = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<()> {
        for worker_idx in 0..opts.workers.max(1) {
            std::thread::Builder::new()
                .name(format!("hamlet-warm-{worker_idx}"))
                .stack_size(hamlet_vk::compile_pool::COMPILER_WORKER_STACK_BYTES)
                .spawn_scoped(scope, || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let t0 = Instant::now();
                    let fail = |what: &str, e: String| {
                        if e.contains("code not found") {
                            missing.fetch_add(1, Ordering::Relaxed);
                        }
                        errors.lock().unwrap().push(format!("{}: {what}: {e}", job.label()));
                    };
                    // A compiler panic on one program must not end the warm-up.
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job {
                        Job::Compute(c) => match compute_spirv(c, &code, &totals, sparse_va, pack_id) {
                            Ok((eff, compiled)) => match warmer.build_labeled(
                                WarmJob::Compute { spirv: &compiled.spirv, local_x: eff.threads[0], wave: compiled.subgroup_size },
                                &job.label(),
                            ) {
                                Ok(tm) => {
                                    totals.built.fetch_add(1, Ordering::Relaxed);
                                    totals.module_us.fetch_add((tm.module_ms * 1e3) as u64, Ordering::Relaxed);
                                    totals.create_us.fetch_add((tm.create_ms * 1e3) as u64, Ordering::Relaxed);
                                }
                                Err(e) => {
                                    totals.failed.fetch_add(1, Ordering::Relaxed);
                                    fail("pipeline", format!("{e:#}"));
                                }
                            },
                            Err(e) => {
                                totals.spirv_failed.fetch_add(1, Ordering::Relaxed);
                                fail("SPIR-V", e);
                            }
                        },
                        Job::Graphics(g, variants) => match graphics_spirv(g, &code, &totals, sparse_va, pack_id) {
                            Ok(ProgramSpirv { first: vs, pixel: fs, subgroup_size }) => {
                                for v in variants {
                                    if g.mesh && !warmer.mesh_supported() {
                                        continue;
                                    }
                                    let pass = v.pass();
                                    let wjob = WarmJob::Graphics {
                                        vs: &vs,
                                        fs: &fs,
                                        state: g.state,
                                        first: crate::gpu::first_stage(g.mesh, subgroup_size),
                                        topology: hamlet_vk::ash::vk::PrimitiveTopology::from_raw(v.topology),
                                        rect_list: v.rect_list,
                                        pass: &pass,
                                    };
                                    match warmer.build_labeled(wjob, &job.label()) {
                                        Ok(tm) => {
                                            totals.built.fetch_add(1, Ordering::Relaxed);
                                            totals.module_us.fetch_add((tm.module_ms * 1e3) as u64, Ordering::Relaxed);
                                            totals.create_us.fetch_add((tm.create_ms * 1e3) as u64, Ordering::Relaxed);
                                        }
                                        Err(e) => {
                                            totals.failed.fetch_add(1, Ordering::Relaxed);
                                            fail("pipeline", format!("{e:#}"));
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                totals.spirv_failed.fetch_add(1, Ordering::Relaxed);
                                fail("SPIR-V", e);
                            }
                        },
                    }));
                    if res.is_err() {
                        totals.spirv_failed.fetch_add(1, Ordering::Relaxed);
                        fail("SPIR-V", "compiler panic".to_string());
                    }
                    let secs = t0.elapsed().as_secs_f64();
                    if secs >= 5.0 {
                        slow.lock().unwrap().push((secs, job.label()));
                    }
                    if opts.verbose && secs >= 1.0 {
                        println!("[warm]   {secs:6.1} s  {}", job.label());
                    }
                    totals.done.fetch_add(1, Ordering::Relaxed);
                }
            })
            .with_context(|| format!("spawn warm worker {worker_idx}"))?;
        }
        // Progress and periodic saves from this thread.
        scope.spawn(|| {
            let (mut last_print, mut last_save) = (Instant::now(), Instant::now());
            while !finished.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(500));
                let done = totals.done.load(Ordering::Relaxed);
                if done >= jobs.len() {
                    break;
                }
                if last_print.elapsed() >= Duration::from_secs(15) {
                    last_print = Instant::now();
                    println!(
                        "[warm] {done}/{} programs, {} pipelines built, {} failed, {:.0} s",
                        jobs.len(),
                        totals.built.load(Ordering::Relaxed),
                        totals.failed.load(Ordering::Relaxed) + totals.spirv_failed.load(Ordering::Relaxed),
                        t_wall.elapsed().as_secs_f64()
                    );
                }
                if last_save.elapsed() >= Duration::from_secs(60) {
                    last_save = Instant::now();
                    if let Err(e) = warmer.save() {
                        eprintln!("[warm] periodic save failed: {e:#}");
                    }
                }
            }
        });
        Ok(())
    })?;
    finished.store(true, Ordering::Release);
    report.cache_bytes_after = warmer.save()?;
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    report.missing_code = missing.load(Ordering::Relaxed);
    report.spirv_from_pack = ld(&totals.from_pack);
    report.spirv_compiled = ld(&totals.compiled);
    report.spirv_failed = ld(&totals.spirv_failed);
    report.pipelines_built = ld(&totals.built);
    report.pipelines_failed = ld(&totals.failed);
    report.compile_seconds = ld(&totals.compile_us) as f64 / 1e6;
    report.module_seconds = ld(&totals.module_us) as f64 / 1e6;
    report.create_seconds = ld(&totals.create_us) as f64 / 1e6;
    let mut slow = slow.into_inner().unwrap();
    slow.sort_by(|a, b| b.0.total_cmp(&a.0));
    report.slowest = slow.iter().take(12).map(|(s, l)| format!("{s:.1} s  {l}")).collect();
    report.errors = errors.into_inner().unwrap();
    report.wall_seconds = t_wall.elapsed().as_secs_f64();
    println!(
        "[warm] done in {:.0} s: {} pipelines built, {} failed; SPIR-V {} from the pack, {} compiled ({:.0} worker-s), {} failed, {} without code; driver {:.0} worker-s; cache {} -> {} KiB",
        report.wall_seconds,
        report.pipelines_built,
        report.pipelines_failed,
        report.spirv_from_pack,
        report.spirv_compiled,
        report.compile_seconds,
        report.spirv_failed,
        report.missing_code,
        report.create_seconds,
        report.cache_bytes_before >> 10,
        report.cache_bytes_after >> 10
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_index_reads_both_namings_and_refuses_a_wrong_hash() {
        let dir = std::env::temp_dir().join(format!("hamlet-warm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (vec![1u8, 2, 3, 4], vec![9u8; 8]);
        let (ha, hb) = (gpu::fnv1a64(&a), gpu::fnv1a64(&b));
        std::fs::write(dir.join(format!("{ha:016x}.bin")), &a).unwrap();
        std::fs::write(dir.join(format!("Compute_{hb:016x}.bin")), &b).unwrap();
        // A file whose name is not its content's hash.
        std::fs::write(dir.join(format!("Pixel_{:016x}.bin", 0x1234u64)), &a).unwrap();
        std::fs::write(dir.join("notes.txt"), b"x").unwrap();
        let mut idx = CodeIndex::default();
        idx.add_dir(&dir);
        assert_eq!(idx.read(ha), Some(a));
        assert_eq!(idx.read(hb), Some(b));
        assert_eq!(idx.read(0x1234), None, "content does not hash to the name");
        assert_eq!(idx.read(77), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_keys_match_the_runtime_caches() {
        let c = ComputeRecipe { cs_hash: 0xabc, rsrc1: 0x402c_0345, rsrc2: 0x8c, threads: [8, 4, 2], wave32: true, code_va: 0x7000 };
        let k = compute_disk_key(&c);
        assert_eq!(k.0, spirv_disk::KIND_COMPUTE);
        assert_eq!(ComputeRecipe::from_disk_key(&k.1), c, "a pack key names the same program");
        let state = hamlet_vk::GraphicsState::default();
        let g = GraphicsRecipe { key: 1, vs_hash: 5, ps_hash: 6, mesh: false, ngg_rsrc: (0, 0), vs_va: 0, ps_va: 0, state, ps_input_ena: 0, ps_wave32: None, ps_col_format: 0, ps_mask_export: false };
        assert_eq!(graphics_disk_key(&g), (spirv_disk::KIND_GRAPHICS, [5, 6, 0, 0]));
        let m = GraphicsRecipe { mesh: true, ngg_rsrc: (0x022c_0343, 0x0009_0022), ..g };
        assert_eq!(graphics_disk_key(&m), (spirv_disk::KIND_MESH, [5, 6, 0x022c_0343u64 << 32, 0x0009_0022u64 << 32]));
    }

    #[test]
    fn seed_keys_are_appended_once() {
        let base = std::env::temp_dir().join(format!("hamlet-warm-keys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (root, seed) = (base.join("root"), base.join("seed"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&seed).unwrap();
        let file = |keys: &[u64]| {
            let mut b = b"HMLTRCP1".to_vec();
            b.extend(keys.iter().flat_map(|k| k.to_le_bytes()));
            b
        };
        std::fs::write(seed.join("recipes.bin"), file(&[1, 2, 3])).unwrap();
        // No file yet: all three keys; then nothing new; a file holding one of them: the rest.
        assert_eq!(merge_key_log(&root, &seed), 3);
        assert_eq!(merge_key_log(&root, &seed), 0);
        std::fs::write(root.join("recipes.bin"), file(&[2])).unwrap();
        assert_eq!(merge_key_log(&root, &seed), 2);
        let mut got = recipes::decode(&std::fs::read(root.join("recipes.bin")).unwrap()).unwrap();
        got.sort_unstable();
        assert_eq!(got, vec![1, 2, 3]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn eds_dedup_collapses_across_programs_and_keeps_spirv_only_jobs() {
        let base_state = hamlet_vk::GraphicsState {
            blend: hamlet_vk::BlendState::OPAQUE,
            cull_mode: 2,
            depth_enable: true,
            depth_write: true,
            ..hamlet_vk::GraphicsState::default()
        };
        let dyn_only_state = hamlet_vk::GraphicsState {
            cull_mode: 3,
            depth_enable: false,
            depth_write: false,
            stencil_enable: true,
            ..base_state
        };
        let diff_blend_state = hamlet_vk::GraphicsState {
            blend: hamlet_vk::BlendState::ALPHA,
            ..base_state
        };
        let mk_prog = |key, vs_hash, ps_hash, state, ps_input_ena| GraphicsRecipe {
            key,
            vs_hash,
            ps_hash,
            mesh: false,
            ngg_rsrc: (0, 0),
            vs_va: 0,
            ps_va: 0,
            state,
            ps_input_ena,
            ps_wave32: None,
            ps_col_format: 0,
            ps_mask_export: false,
        };
        let mut all = PipelineRecipes::default();
        all.programs.insert(1, mk_prog(1, 0x10, 0x20, base_state, 0));
        all.programs.insert(2, mk_prog(2, 0x10, 0x20, dyn_only_state, 0));
        all.programs.insert(3, mk_prog(3, 0x10, 0x20, diff_blend_state, 0));
        all.programs.insert(4, mk_prog(4, 0x10, 0x20, base_state, 0x8802));
        all.programs.insert(5, mk_prog(5, 0x30, 0x40, base_state, 0));
        all.programs.insert(6, mk_prog(6, 0x30, 0x40, dyn_only_state, 0));
        // Program 7 matches Program 1's hashes/salt/state, but has a distinct `getpc` VS VA ->
        // distinct `graphics_disk_key`, so EDS dedup must NOT collapse its variant into Program 1.
        let mut p7 = mk_prog(7, 0x10, 0x20, base_state, 0);
        p7.vs_va = 0x7ff6_0000_1000;
        all.programs.insert(7, p7);

        let v_tri_list = Variant { topology: 3, rect_list: false, depth: 130, colors: vec![97] };
        let v_tri_strip = Variant { topology: 4, rect_list: false, depth: 130, colors: vec![97] };
        all.variants.insert(1, vec![v_tri_list.clone(), v_tri_strip.clone()]);
        all.variants.insert(2, vec![v_tri_list.clone()]);
        all.variants.insert(3, vec![v_tri_list.clone()]);
        all.variants.insert(4, vec![v_tri_list.clone()]);
        all.variants.insert(7, vec![v_tri_list.clone()]);

        let (eds_jobs, eds_stats) = build_jobs(&all, true);
        // Program 1 collapses TRIANGLE_STRIP into TRIANGLE_LIST (1 dedup), Program 2 collapses
        // across programs into Program 1 (1 dedup). Programs 3, 4 & 7 remain distinct (blend,
        // salt, and `vs_va`). Programs 5 & 6 have no variants and share one SPIR-V disk key -> 1
        // SPIR-V-only job.
        assert_eq!(eds_stats.eds_deduped, 2);
        assert_eq!(eds_stats.no_variants, 2);
        assert_eq!(eds_stats.spirv_only, 1);
        let variant_total: usize = eds_jobs
            .iter()
            .map(|j| match j {
                Job::Graphics(_, vs) => vs.len(),
                Job::Compute(_) => 0,
            })
            .sum();
        assert_eq!(variant_total, 4);
        let spirv_only_jobs = eds_jobs.iter().filter(|j| matches!(j, Job::Graphics(_, vs) if vs.is_empty())).count();
        assert_eq!(spirv_only_jobs, 1);

        // Non-EDS preserves all 6 variants across programs 1..=4, 7, plus the 1 SPIR-V-only job.
        let (no_eds_jobs, no_eds_stats) = build_jobs(&all, false);
        assert_eq!(no_eds_stats.eds_deduped, 0);
        assert_eq!(no_eds_stats.no_variants, 2);
        assert_eq!(no_eds_stats.spirv_only, 1);
        let no_eds_variants: usize = no_eds_jobs
            .iter()
            .map(|j| match j {
                Job::Graphics(_, vs) => vs.len(),
                Job::Compute(_) => 0,
            })
            .sum();
        assert_eq!(no_eds_variants, 6);
    }

    #[test]
    fn seed_merge_preserves_ps_metadata_records() {
        let base = std::env::temp_dir().join(format!("hamlet-warm-seed-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("root");
        let seed = base.join("seed");
        std::fs::create_dir_all(root.join("v1")).unwrap();
        std::fs::create_dir_all(seed.join("v1")).unwrap();

        let g = GraphicsRecipe {
            key: 0xDEAD_BEEF,
            vs_hash: 0x1111,
            ps_hash: 0x2222,
            mesh: true,
            ngg_rsrc: (0x022c_0343, 0x0009_0022),
            vs_va: 0,
            ps_va: 0,
            state: hamlet_vk::GraphicsState::default(),
            ps_input_ena: 0x8802,
            ps_wave32: Some(true),
            ps_col_format: 0x0000_0044,
            ps_mask_export: true,
        };
        let v = Variant { topology: 3, rect_list: false, depth: 130, colors: vec![97] };
        let mut seed_bytes = b"HMLTRCP2".to_vec();
        seed_bytes.extend(recipes::encode_program(&g));
        seed_bytes.extend(recipes::encode_ps_input(g.key, g.ps_input_ena));
        seed_bytes.extend(recipes::encode_ps_wave32(g.key, true));
        seed_bytes.extend(recipes::encode_ps_export_meta(g.key, g.ps_col_format, g.ps_mask_export));
        seed_bytes.extend(recipes::encode_variant(g.key, &v));
        std::fs::write(seed.join("v1").join("pipelines.bin"), &seed_bytes).unwrap();

        let opts = WarmOptions {
            cache_root: root.clone(),
            seeds: vec![seed.clone()],
            shader_dirs: Vec::new(),
            workers: 1,
            dry_run: true,
            verbose: false,
        };
        let _ = gather(&opts).unwrap();
        let merged_bytes = std::fs::read(root.join("v1").join("pipelines.bin")).unwrap();
        let (decoded, _) = recipes::decode_pipelines(&merged_bytes).unwrap();
        let got = decoded.programs.get(&g.key).copied().expect("merged graphics program present");
        assert_eq!(got.ps_input_ena, 0x8802);
        assert_eq!(got.ps_wave32, Some(true));
        assert_eq!(got.ps_col_format, 0x0000_0044);
        assert!(got.ps_mask_export);
        assert_eq!(decoded.variants.get(&g.key), Some(&vec![v]));
        let _ = std::fs::remove_dir_all(&base);
    }
}
