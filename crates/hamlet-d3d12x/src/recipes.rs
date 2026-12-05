//! Pipeline recipe log (m6 phase 3B): content keys of the native PSOs that earlier runs drew
//! or dispatched, so a later run compiles and registers them when the title *creates* them
//! (`DeserializeGraphicsPipelineStateX`, derived PSOs, compute PSOs) instead of at their first
//! draw. Their Vulkan pipelines then build on the compile pool during loading, not while 3D
//! frames skip their draws (m6 p3a3 d12: ~963 builds still queued at f4399).
//!
//! File: `<cache root>\v1\recipes.bin`, magic `HMLTRCP1` followed by little-endian `u64` keys,
//! appended as they are first seen (a torn tail is ignored). `HAMLET_RECIPES=0` turns both the
//! log and the warm-up off; `HAMLET_PIPELINE_CACHE=0` (no cache root) does too.
//!
//! Key = FNV-1a over a kind byte, the native code hashes and the decoded fixed-function state,
//! so a PSO whose state differs is a different recipe. Nothing in a key is a pointer.

use crate::gpu::{NativeCompute, NativeProgram};
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 8] = b"HMLTRCP1";

struct Log {
    known: HashSet<u64>,
    /// Keys loaded from disk at start (the warm-up set).
    loaded: usize,
    file: Option<std::fs::File>,
}

/// Warm-ups started at PSO creation and keys appended this run.
pub static WARMUPS: AtomicU64 = AtomicU64::new(0);
pub static NOTED: AtomicU64 = AtomicU64::new(0);

fn path() -> Option<PathBuf> {
    if std::env::var("HAMLET_RECIPES").is_ok_and(|v| v == "0") {
        return None;
    }
    hamlet_vk::compile_pool::cache_dir().map(|d| d.join("recipes.bin"))
}

/// Parse a recipe file (`None` when the magic is wrong).
pub fn decode(bytes: &[u8]) -> Option<Vec<u64>> {
    if bytes.len() < 8 || &bytes[..8] != MAGIC {
        return None;
    }
    Some(bytes[8..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn log() -> &'static Mutex<Log> {
    static L: OnceLock<Mutex<Log>> = OnceLock::new();
    L.get_or_init(|| {
        let mut known = HashSet::new();
        let mut file = None;
        if let Some(p) = path() {
            let existing = std::fs::read(&p).ok().and_then(|b| decode(&b));
            if let Some(keys) = &existing {
                known.extend(keys.iter().copied());
            }
            let _ = std::fs::create_dir_all(p.parent().unwrap_or(std::path::Path::new(".")));
            // A file with a wrong header (or none) is started over.
            let opened = if existing.is_some() {
                std::fs::OpenOptions::new().append(true).open(&p)
            } else {
                std::fs::File::create(&p).and_then(|mut f| f.write_all(MAGIC).map(|_| f))
            };
            file = opened.ok();
            eprintln!("[hamlet-d3d12x] pipeline recipes: {} known ({})", known.len(), p.display());
        }
        let loaded = known.len();
        Mutex::new(Log { known, loaded, file })
    })
}

fn fnv(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in parts {
        for &b in *p {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h = (h ^ 0xFF).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Recipe key of a graphics / mesh program.
pub fn graphics_key(n: &NativeProgram) -> u64 {
    let state = format!("{:?}", n.state);
    // m6 p3i / p3m13b: a non-default pixel-input register or explicit PS_W32_EN is part of the
    // program (keys of default programs without explicit PS_W32_EN keep their recorded recipes).
    let salt = crate::gpu::ps_compile_salt(n.ps_input_ena, n.ps_wave32, n.ps_col_format, n.ps_mask_export);
    if salt != 0 {
        return fnv(&[if n.mesh { b"M" } else { b"G" }, &n.vs_hash.to_le_bytes(), &n.ps_hash.to_le_bytes(), state.as_bytes(), &salt.to_le_bytes()]);
    }
    fnv(&[if n.mesh { b"M" } else { b"G" }, &n.vs_hash.to_le_bytes(), &n.ps_hash.to_le_bytes(), state.as_bytes()])
}

/// Recipe key of a compute program from raw `(cs_hash, packet)` bytes.
pub(crate) fn compute_key_raw(cs_hash: u64, packet: &[u8]) -> u64 {
    fnv(&[b"C", &cs_hash.to_le_bytes(), packet])
}

/// Recipe key of a compute program (code + dispatch packet).
pub fn compute_key(n: &NativeCompute) -> u64 {
    n.recipe_key
}

/// Whether an earlier run registered a PSO with this key (and recipes are on).
pub fn known(key: u64) -> bool {
    let l = log().lock().unwrap();
    l.file.is_some() && l.loaded > 0 && l.known.contains(&key)
}

/// Record that a PSO with this key was registered (first time only; appended at once, so the
/// log survives a crash of the run).
pub fn note(key: u64) {
    let mut l = log().lock().unwrap();
    if l.file.is_none() || !l.known.insert(key) {
        return;
    }
    NOTED.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = l.file.as_mut() {
        let _ = f.write_all(&key.to_le_bytes());
    }
}

/// `(keys loaded at start, warm-ups started, keys appended)` for the report.
pub fn stats() -> (usize, u64, u64) {
    let loaded = log().lock().unwrap().loaded;
    (loaded, WARMUPS.load(Ordering::Relaxed), NOTED.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------------------------
// Pipeline recipes, version 2 (m6 phase 3G): everything needed to rebuild a pipeline offline
// ---------------------------------------------------------------------------------------------
//
// `recipes.bin` holds keys only, so a pipeline can be recognised but not rebuilt without the
// title. `<cache root>\v1\pipelines.bin` (magic `HMLTRCP2`) holds, as `len u32 | crc32 u32 |
// body` records appended when first seen:
//
// * tag 1, compute program: code hash, `RSRC1`, `RSRC2`, thread counts, wave32, code VA;
// * tag 2, graphics / mesh program: recipe key, VS and PS code hashes, mesh flag, NGG
//   registers, code VAs, the 82-byte fixed-function state;
// * tag 3, variant of a graphics program: recipe key, topology, RECTLIST flag, depth format,
//   colour formats (the pass a draw of it ran in).
//
// The native code of every recorded program is stored once as `<cache root>\v1\code\<hash>.bin`.
// `hamlet-cli warm` (`warm.rs`) reads these to compile and build every pipeline offline; a live
// run uses the variants to start a registered program's Vulkan builds at PSO creation instead
// of at its first draw. `HAMLET_RECIPES=0` turns this log off with the key log.

const MAGIC2: &[u8; 8] = b"HMLTRCP2";

/// A compute program as its compile key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputeRecipe {
    pub cs_hash: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub wave32: bool,
    /// Guest VA of the code (`s_getpc_b64` users only), else 0.
    pub code_va: u64,
}

impl ComputeRecipe {
    pub fn regs(&self) -> crate::gpu::ComputeRegs {
        crate::gpu::ComputeRegs { rsrc1: self.rsrc1, rsrc2: self.rsrc2, threads: self.threads, wave32: self.wave32 }
    }

    /// From a SPIR-V pack key (`spirv_disk`, kind compute).
    pub fn from_disk_key(k: &[u64; 4]) -> Self {
        Self {
            cs_hash: k[0],
            rsrc1: (k[1] >> 32) as u32,
            rsrc2: k[1] as u32,
            threads: [(k[2] & 0x1F_FFFF) as u32, ((k[2] >> 21) & 0x1F_FFFF) as u32, ((k[2] >> 42) & 0x1F_FFFF) as u32],
            wave32: k[2] >> 63 != 0,
            code_va: k[3],
        }
    }
}

/// A graphics or mesh program (shader pair + fixed-function state).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphicsRecipe {
    /// [`graphics_key`].
    pub key: u64,
    pub vs_hash: u64,
    pub ps_hash: u64,
    pub mesh: bool,
    pub ngg_rsrc: (u32, u32),
    pub vs_va: u64,
    pub ps_va: u64,
    pub state: hamlet_vk::GraphicsState,
    /// Pixel stage `SPI_PS_INPUT_ENA` (m6 p3i; 0 = default). Stored in its own record (type 4).
    pub ps_input_ena: u32,
    /// Pixel stage `SPI_PS_IN_CONTROL.PS_W32_EN` (m6 p3m13b; `None` = unknown/heuristic).
    /// Stored in its own record (type 5).
    pub ps_wave32: Option<bool>,
    /// Pixel stage `SPI_SHADER_COL_FORMAT` (non-zero only when special C4 decoding applies).
    /// Stored with `ps_mask_export` in its own record (type 6, m6 p3m14b).
    pub ps_col_format: u32,
    /// Pixel stage `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (bit 8; m6 p3m14b C5).
    pub ps_mask_export: bool,
}

/// One pass a graphics program was drawn in (raw `VkPrimitiveTopology` / `VkFormat` values).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variant {
    pub topology: i32,
    pub rect_list: bool,
    pub depth: i32,
    pub colors: Vec<i32>,
}

impl Variant {
    pub fn pass(&self) -> hamlet_vk::pipeline::PassFormats {
        use hamlet_vk::ash::vk;
        hamlet_vk::pipeline::PassFormats { colors: self.colors.iter().map(|&c| vk::Format::from_raw(c)).collect(), depth: vk::Format::from_raw(self.depth) }
    }

    pub fn of(v: &hamlet_vk::PipelineVariant) -> Self {
        Self { topology: v.topology.as_raw(), rect_list: v.rect_list, depth: v.pass.depth.as_raw(), colors: v.pass.colors.iter().map(|c| c.as_raw()).collect() }
    }

    pub fn for_pso(&self, pso: usize) -> hamlet_vk::PipelineVariant {
        hamlet_vk::PipelineVariant { pso, topology: hamlet_vk::ash::vk::PrimitiveTopology::from_raw(self.topology), rect_list: self.rect_list, pass: self.pass() }
    }
}

/// Decoded contents of a `pipelines.bin`.
#[derive(Debug, Default, Clone)]
pub struct PipelineRecipes {
    pub computes: Vec<ComputeRecipe>,
    pub programs: std::collections::HashMap<u64, GraphicsRecipe>,
    pub variants: std::collections::HashMap<u64, Vec<Variant>>,
}

impl PipelineRecipes {
    /// Add the records of `other` that are not here yet.
    pub fn merge(&mut self, other: &PipelineRecipes) {
        for c in &other.computes {
            if !self.computes.contains(c) {
                self.computes.push(*c);
            }
        }
        for (k, p) in &other.programs {
            self.programs.entry(*k).or_insert(*p);
        }
        for (k, vs) in &other.variants {
            let mine = self.variants.entry(*k).or_default();
            for v in vs {
                if !mine.contains(v) {
                    mine.push(v.clone());
                }
            }
        }
    }

    /// Number of (program, variant) pairs.
    pub fn variant_count(&self) -> usize {
        self.variants.values().map(Vec::len).sum()
    }
}

fn record(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&hamlet_vk::compile_pool::crc32(body).to_le_bytes());
    out.extend_from_slice(body);
    out
}

pub fn encode_compute(c: &ComputeRecipe) -> Vec<u8> {
    let mut b = vec![1u8];
    b.extend_from_slice(&c.cs_hash.to_le_bytes());
    for w in [c.rsrc1, c.rsrc2, c.threads[0], c.threads[1], c.threads[2], c.wave32 as u32] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&c.code_va.to_le_bytes());
    record(&b)
}

pub fn encode_program(g: &GraphicsRecipe) -> Vec<u8> {
    let mut b = vec![2u8];
    for q in [g.key, g.vs_hash, g.ps_hash, g.vs_va, g.ps_va] {
        b.extend_from_slice(&q.to_le_bytes());
    }
    for w in [g.mesh as u32, g.ngg_rsrc.0, g.ngg_rsrc.1] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&g.state.to_bytes());
    record(&b)
}

/// Type-4 record: the pixel-input register of program `key` (m6 p3i; only for non-zero values,
/// so older readers skip it and older files keep the default).
pub fn encode_ps_input(key: u64, ena: u32) -> Vec<u8> {
    let mut b = vec![4u8];
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&ena.to_le_bytes());
    record(&b)
}

/// Type-5 record: explicit `SPI_PS_IN_CONTROL.PS_W32_EN` of program `key` (m6 p3m13b).
pub fn encode_ps_wave32(key: u64, wave32: bool) -> Vec<u8> {
    let mut b = vec![5u8];
    b.extend_from_slice(&key.to_le_bytes());
    b.push(u8::from(wave32));
    record(&b)
}

/// Type-6 record: `SPI_SHADER_COL_FORMAT` (C4) and `DB_SHADER_CONTROL.MASK_EXPORT_ENABLE` (C5)
/// of program `key` (m6 p3m14b; emitted only when non-default).
pub fn encode_ps_export_meta(key: u64, col_format: u32, mask_export: bool) -> Vec<u8> {
    let mut b = vec![6u8];
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&col_format.to_le_bytes());
    b.push(u8::from(mask_export));
    record(&b)
}

pub fn encode_variant(key: u64, v: &Variant) -> Vec<u8> {
    let mut b = vec![3u8];
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&v.topology.to_le_bytes());
    b.push(v.rect_list as u8);
    b.extend_from_slice(&v.depth.to_le_bytes());
    b.push(v.colors.len() as u8);
    for c in &v.colors {
        b.extend_from_slice(&c.to_le_bytes());
    }
    record(&b)
}

/// Parse a `pipelines.bin` (`None` when the magic is wrong); stops at the first torn or
/// CRC-failing record. Also returns the length of the valid prefix.
pub fn decode_pipelines(file: &[u8]) -> Option<(PipelineRecipes, usize)> {
    if file.len() < 8 || &file[..8] != MAGIC2 {
        return None;
    }
    let mut out = PipelineRecipes::default();
    let mut seen = HashSet::new();
    let mut o = 8;
    while o + 8 <= file.len() {
        let len = u32::from_le_bytes(file[o..o + 4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(file[o + 4..o + 8].try_into().unwrap());
        let Some(b) = file.get(o + 8..o + 8 + len) else { break };
        if b.is_empty() || hamlet_vk::compile_pool::crc32(b) != crc {
            break;
        }
        let q = |at: usize| b.get(at..at + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap()));
        let w = |at: usize| b.get(at..at + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let parsed = (|| {
            match b[0] {
                1 => {
                    let c = ComputeRecipe { cs_hash: q(1)?, rsrc1: w(9)?, rsrc2: w(13)?, threads: [w(17)?, w(21)?, w(25)?], wave32: w(29)? != 0, code_va: q(33)? };
                    if seen.insert(c) {
                        out.computes.push(c);
                    }
                }
                2 => {
                    let state = hamlet_vk::GraphicsState::from_bytes(b.get(53..)?)?;
                    let g = GraphicsRecipe {
                        key: q(1)?,
                        vs_hash: q(9)?,
                        ps_hash: q(17)?,
                        vs_va: q(25)?,
                        ps_va: q(33)?,
                        mesh: w(41)? != 0,
                        ngg_rsrc: (w(45)?, w(49)?),
                        state,
                        ps_input_ena: 0,
                        ps_wave32: None,
                        ps_col_format: 0,
                        ps_mask_export: false,
                    };
                    out.programs.entry(g.key).or_insert(g);
                }
                4 => {
                    let (key, ena) = (q(1)?, w(9)?);
                    if let Some(g) = out.programs.get_mut(&key) {
                        g.ps_input_ena = ena;
                    }
                }
                5 => {
                    let key = q(1)?;
                    let w32 = *b.get(9)? != 0;
                    if let Some(g) = out.programs.get_mut(&key) {
                        g.ps_wave32 = Some(w32);
                    }
                }
                6 => {
                    let key = q(1)?;
                    let col_fmt = w(9)?;
                    let mask_exp = *b.get(13)? != 0;
                    if let Some(g) = out.programs.get_mut(&key) {
                        g.ps_col_format = col_fmt;
                        g.ps_mask_export = mask_exp;
                    }
                }
                3 => {
                    let n = *b.get(18)? as usize;
                    let colors = (0..n).map(|i| w(19 + 4 * i).map(|c| c as i32)).collect::<Option<Vec<i32>>>()?;
                    let v = Variant { topology: w(9)? as i32, rect_list: *b.get(13)? != 0, depth: w(14)? as i32, colors };
                    let list = out.variants.entry(q(1)?).or_default();
                    if !list.contains(&v) {
                        list.push(v);
                    }
                }
                _ => {}
            }
            Some(())
        })();
        if parsed.is_none() {
            break;
        }
        o += 8 + len;
    }
    Some((out, o))
}

struct Log2 {
    known: PipelineRecipes,
    computes: HashSet<ComputeRecipe>,
    file: Option<std::fs::File>,
    code_dir: Option<PathBuf>,
}

/// `<cache root>\v1\pipelines.bin` (`None` = recipes or disk caches off).
pub fn pipelines_path() -> Option<PathBuf> {
    path().map(|p| p.with_file_name("pipelines.bin"))
}

/// Open `p` for appending, starting it over when its header is wrong; returns what it holds.
pub fn open_pipelines(p: &std::path::Path) -> (PipelineRecipes, Option<std::fs::File>) {
    let _ = std::fs::create_dir_all(p.parent().unwrap_or(std::path::Path::new(".")));
    let existing = std::fs::read(p).ok().and_then(|b| decode_pipelines(&b));
    let file = match &existing {
        Some((_, valid)) => std::fs::OpenOptions::new().write(true).open(p).and_then(|f| {
            // Drop a torn tail so appended records stay readable.
            f.set_len(*valid as u64)?;
            std::fs::OpenOptions::new().append(true).open(p)
        }),
        None => std::fs::File::create(p).and_then(|mut f| f.write_all(MAGIC2).map(|_| f)),
    };
    (existing.map(|e| e.0).unwrap_or_default(), file.ok())
}

fn log2() -> &'static Mutex<Log2> {
    static L: OnceLock<Mutex<Log2>> = OnceLock::new();
    L.get_or_init(|| {
        let (mut known, mut file, mut code_dir) = (PipelineRecipes::default(), None, None);
        if let Some(p) = pipelines_path() {
            (known, file) = open_pipelines(&p);
            let dir = p.with_file_name("code");
            let _ = std::fs::create_dir_all(&dir);
            code_dir = Some(dir);
            eprintln!(
                "[hamlet-d3d12x] pipeline recipes v2: {} compute, {} graphics programs, {} variants ({})",
                known.computes.len(),
                known.programs.len(),
                known.variant_count(),
                p.display()
            );
        }
        let computes = known.computes.iter().copied().collect();
        Mutex::new(Log2 { known, computes, file, code_dir })
    })
}

/// Store the native code of a program once as `<code dir>\<hash>.bin`.
pub fn store_code(dir: &std::path::Path, hash: u64, code: &[u8]) {
    let p = dir.join(format!("{hash:016x}.bin"));
    if !code.is_empty() && !p.exists() {
        let _ = hamlet_vk::compile_pool::atomic_write(&p, code);
    }
}

/// Record a registered compute program (first time only).
pub fn note_compute_program(n: &NativeCompute, regs: &crate::gpu::ComputeRegs, code_va: Option<u64>) {
    let c = ComputeRecipe { cs_hash: n.cs_hash, rsrc1: regs.rsrc1, rsrc2: regs.rsrc2, threads: regs.threads, wave32: regs.wave32, code_va: code_va.unwrap_or(0) };
    let mut l = log2().lock().unwrap();
    if l.file.is_none() || !l.computes.insert(c) {
        return;
    }
    l.known.computes.push(c);
    if let Some(d) = &l.code_dir {
        n.with_blobs(|cs, _, _, _| store_code(d, n.cs_hash, cs));
    }
    if let Some(f) = l.file.as_mut() {
        let _ = f.write_all(&encode_compute(&c));
    }
}

/// Record a registered graphics / mesh program (first time only); returns the variants earlier
/// draws of it were recorded with (this run included).
pub fn note_graphics_program(n: &NativeProgram, vs_va: Option<u64>, ps_va: Option<u64>) -> Vec<Variant> {
    let key = graphics_key(n);
    let mut l = log2().lock().unwrap();
    if l.file.is_none() {
        return Vec::new();
    }
    if !l.known.programs.contains_key(&key) {
        let g = GraphicsRecipe {
            key,
            vs_hash: n.vs_hash,
            ps_hash: n.ps_hash,
            mesh: n.mesh,
            ngg_rsrc: n.ngg_rsrc,
            vs_va: vs_va.unwrap_or(0),
            ps_va: ps_va.unwrap_or(0),
            state: n.state,
            ps_input_ena: n.ps_input_ena,
            ps_wave32: n.ps_wave32,
            ps_col_format: n.ps_col_format,
            ps_mask_export: n.ps_mask_export,
        };
        l.known.programs.insert(key, g);
        if let Some(d) = &l.code_dir {
            n.with_bytecode(|vs, ps| {
                store_code(d, n.vs_hash, vs);
                store_code(d, n.ps_hash, ps);
            });
        }
        if let Some(f) = l.file.as_mut() {
            let _ = f.write_all(&encode_program(&g));
            if g.ps_input_ena != 0 {
                let _ = f.write_all(&encode_ps_input(key, g.ps_input_ena));
            }
            if let Some(w32) = g.ps_wave32 {
                let _ = f.write_all(&encode_ps_wave32(key, w32));
            }
            if g.ps_col_format != 0 || g.ps_mask_export {
                let _ = f.write_all(&encode_ps_export_meta(key, g.ps_col_format, g.ps_mask_export));
            }
        }
    } else {
        if n.ps_input_ena != 0 && l.known.programs.get(&key).is_some_and(|g| g.ps_input_ena != n.ps_input_ena) {
            // A program recorded before m6 p3i: add its pixel-input register.
            if let Some(g) = l.known.programs.get_mut(&key) {
                g.ps_input_ena = n.ps_input_ena;
            }
            if let Some(f) = l.file.as_mut() {
                let _ = f.write_all(&encode_ps_input(key, n.ps_input_ena));
            }
        }
        if let Some(w32) = n.ps_wave32
            && l.known.programs.get(&key).is_some_and(|g| g.ps_wave32 != Some(w32))
        {
            if let Some(g) = l.known.programs.get_mut(&key) {
                g.ps_wave32 = Some(w32);
            }
            if let Some(f) = l.file.as_mut() {
                let _ = f.write_all(&encode_ps_wave32(key, w32));
            }
        }
        if (n.ps_col_format != 0 || n.ps_mask_export)
            && l.known
                .programs
                .get(&key)
                .is_some_and(|g| g.ps_col_format != n.ps_col_format || g.ps_mask_export != n.ps_mask_export)
        {
            if let Some(g) = l.known.programs.get_mut(&key) {
                g.ps_col_format = n.ps_col_format;
                g.ps_mask_export = n.ps_mask_export;
            }
            if let Some(f) = l.file.as_mut() {
                let _ = f.write_all(&encode_ps_export_meta(key, n.ps_col_format, n.ps_mask_export));
            }
        }
    }
    l.known.variants.get(&key).cloned().unwrap_or_default()
}

/// Record that the program with recipe key `key` was drawn in the pass of `v` (first time only).
pub fn note_variant(key: u64, v: Variant) {
    let mut l = log2().lock().unwrap();
    if l.file.is_none() {
        return;
    }
    let list = l.known.variants.entry(key).or_default();
    if list.contains(&v) {
        return;
    }
    list.push(v.clone());
    VARIANTS_NOTED.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = l.file.as_mut() {
        let _ = f.write_all(&encode_variant(key, &v));
    }
}

/// Variants appended this run and pipeline builds started ahead of their first use.
pub static VARIANTS_NOTED: AtomicU64 = AtomicU64::new(0);
pub static PREBUILDS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_file_decodes_and_ignores_a_torn_tail() {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&7u64.to_le_bytes());
        b.extend_from_slice(&9u64.to_le_bytes());
        b.extend_from_slice(&[1, 2, 3]);
        assert_eq!(decode(&b), Some(vec![7, 9]));
        assert_eq!(decode(b"NOTMAGIC"), None);
    }

    #[test]
    fn keys_depend_on_code_and_state() {
        let mut a = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], hamlet_vk::GraphicsState::default());
        let k0 = graphics_key(&a);
        a.state.depth_enable = true;
        assert_ne!(graphics_key(&a), k0);
        let b = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 9], hamlet_vk::GraphicsState::default());
        assert_ne!(graphics_key(&b), k0);
        // Pointers (code hosts) are not part of the key.
        let c = NativeProgram::new(vec![1, 2, 3, 4], vec![5, 6, 7, 8], hamlet_vk::GraphicsState::default()).with_code_hosts(0x1000, 0x2000);
        assert_eq!(graphics_key(&c), k0);
    }

    #[test]
    fn pipeline_recipes_round_trip_and_stop_at_a_torn_record() {
        let c = ComputeRecipe { cs_hash: 0x691f, rsrc1: 0x402c_0345, rsrc2: 0x8c, threads: [32, 1, 1], wave32: true, code_va: 0 };
        let mut state = hamlet_vk::GraphicsState::default();
        state.depth_enable = true;
        state.mrt_blend[3].write_mask = 5;
        state.stencil_back.pass = 3;
        let g = GraphicsRecipe { key: 77, vs_hash: 1, ps_hash: 2, mesh: true, ngg_rsrc: (0x022c_0343, 0x0009_0022), vs_va: 0, ps_va: 0x1234_5678_9abc, state, ps_input_ena: 0x8802, ps_wave32: None, ps_col_format: 0, ps_mask_export: false };
        let v1 = Variant { topology: 3, rect_list: false, depth: 130, colors: vec![97, 64, 37] };
        let v2 = Variant { topology: 3, rect_list: true, depth: 0, colors: vec![] };
        let mut f = MAGIC2.to_vec();
        f.extend(encode_compute(&c));
        f.extend(encode_program(&g));
        f.extend(encode_ps_input(77, g.ps_input_ena));
        f.extend(encode_variant(77, &v1));
        f.extend(encode_variant(77, &v1));
        let good = f.len();
        f.extend(encode_variant(77, &v2));
        let (r, valid) = decode_pipelines(&f).unwrap();
        assert_eq!(valid, f.len());
        assert_eq!(r.computes, vec![c]);
        assert_eq!(r.programs.get(&77), Some(&g));
        assert_eq!(r.variants.get(&77), Some(&vec![v1.clone(), v2.clone()]), "duplicates collapse");
        assert_eq!(r.variant_count(), 2);
        // Torn tail: the last record is dropped, the valid prefix ends before it.
        let (r, valid) = decode_pipelines(&f[..f.len() - 2]).unwrap();
        assert_eq!((valid, r.variant_count()), (good, 1));
        assert!(decode_pipelines(b"HMLTRCP1").is_none());
        // The state survives its byte form, the pass its raw formats.
        assert_eq!(hamlet_vk::GraphicsState::from_bytes(&state.to_bytes()), Some(state));
        assert_eq!(Variant::of(&v1.for_pso(9)), v1);
        // A SPIR-V pack key decodes to the same compute recipe.
        let k = [c.cs_hash, ((c.rsrc1 as u64) << 32) | c.rsrc2 as u64, 32 | 1 << 21 | 1 << 42 | 1 << 63, 0];
        assert_eq!(ComputeRecipe::from_disk_key(&k), c);
        // Merging adds only what is new.
        let mut m = PipelineRecipes::default();
        m.merge(&r);
        m.merge(&r);
        assert_eq!((m.computes.len(), m.programs.len(), m.variant_count()), (1, 1, 1));
    }
}
