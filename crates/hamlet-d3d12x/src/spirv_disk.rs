//! On-disk cache of RDNA 2 -> SPIR-V compiles: `<cache root>\v1\spirv\<compiler id>.pack`.
//!
//! The file starts with a 64-byte header (magic `HMLTCACH`, format 2, kind 1, the
//! [`COMPILER_ID`] of this build) followed by append-only records:
//!
//! `body_len u32 | crc32(body) u32 | body`, body = `kind u32 | ok u32 | key [u64; 4] |`
//! then for `ok = 1` `subgroup size u32 | module count u32` and per module `word count u32,
//! words`, for `ok = 0` the error text (known failures are not retried).
//!
//! Format 2 (M7-V3) added the subgroup size ([`Record::subgroup_size`]). A pack of another
//! format starts over like one of another compiler build; [`scan_keys`] still lists the keys of
//! format-1 packs (the key layout is unchanged) for `hamlet-cli warm --seed`.
//!
//! Keys: graphics `(vs hash, ps hash, vs code VA, ps code VA)`, compute `(cs hash,
//! RSRC1 << 32 | RSRC2, thread counts, code VA)`; the code VA is 0 unless the code uses
//! `s_getpc_b64` (the same keys as the in-memory caches in `gpu.rs`). On load the file is
//! scanned up to the first short or CRC-failing record and truncated there (a torn tail from a
//! killed process). A header from another compiler build starts a new file. The directory is
//! [`hamlet_vk::compile_pool::cache_dir`]; `HAMLET_PIPELINE_CACHE=0` turns it off.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(test))]
use std::sync::{Mutex, OnceLock};

use crate::native_compile::{ComputeSpirv, ProgramSpirv};

/// Hash of the compiler sources (see `build.rs`).
pub const COMPILER_ID: &str = env!("HAMLET_COMPILER_ID");

const MAGIC: &[u8; 8] = b"HMLTCACH";
const FORMAT: u32 = 2;
/// Formats whose record prefix (`kind | ok | key`) [`scan_keys`] can list.
const KEY_LISTABLE_FORMATS: [u32; 2] = [1, FORMAT];
const KIND_SPIRV: u32 = 1;
const HEADER: usize = 64;

pub const KIND_GRAPHICS: u32 = 1;
pub const KIND_COMPUTE: u32 = 2;
/// NGG programs (`MeshEXT` + optional PS).
pub const KIND_MESH: u32 = 3;

pub type Key = (u32, [u64; 4]);
pub type Entry = Result<Record, String>;

/// A successfully compiled program as stored in the pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// SPIR-V modules: one for compute, `[vertex or mesh, pixel (may be empty)]` for graphics.
    pub modules: Vec<Vec<u32>>,
    /// `requiredSubgroupSize` of the first module's pipeline stage
    /// (`hamlet_spv::CompiledShader::subgroup_size`; 0 = don't care).
    pub subgroup_size: u32,
}

impl Record {
    /// The record of a compiled compute program.
    pub fn of_compute(c: &ComputeSpirv) -> Self {
        Self { modules: vec![c.spirv.clone()], subgroup_size: c.subgroup_size }
    }

    /// The record of a compiled graphics or NGG program.
    pub fn of_program(p: &ProgramSpirv) -> Self {
        Self { modules: vec![p.first.clone(), p.pixel.clone()], subgroup_size: p.subgroup_size }
    }

    /// The compute program of a [`KIND_COMPUTE`] record.
    pub fn into_compute(mut self) -> Result<ComputeSpirv, String> {
        let spirv = self.modules.pop().ok_or_else(|| "empty disk record".to_string())?;
        Ok(ComputeSpirv { spirv, subgroup_size: self.subgroup_size })
    }

    /// The program of a [`KIND_GRAPHICS`] / [`KIND_MESH`] record (exactly two modules).
    pub fn into_program(mut self) -> Result<ProgramSpirv, String> {
        match (self.modules.len(), self.modules.pop(), self.modules.pop()) {
            (2, Some(pixel), Some(first)) => Ok(ProgramSpirv { first, pixel, subgroup_size: self.subgroup_size }),
            _ => Err("malformed disk record".to_string()),
        }
    }
}

/// [`COMPILER_ID`] mixed with an explicit `variant` from [`hamlet_spv::codegen_variant_for_sparse_va`].
pub fn compiler_id_for_variant(variant: u64) -> u64 {
    let base = u64::from_str_radix(COMPILER_ID, 16).unwrap_or(0);
    base ^ variant.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// [`COMPILER_ID`] mixed with [`hamlet_spv::codegen_variant`] (`HAMLET_LEGACY_CFG`,
/// `HAMLET_LEGACY_BDA`, `HAMLET_HW_RT`, `HAMLET_SPV_FAST`, `HAMLET_SPV_DIAG`,
/// `HAMLET_SPARSE_VA`): each lowering gets its own pack file.
pub fn current_compiler_id() -> u64 {
    compiler_id_for_variant(hamlet_spv::codegen_variant())
}

fn header(id: u64) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&FORMAT.to_le_bytes());
    h[12..16].copy_from_slice(&KIND_SPIRV.to_le_bytes());
    h[16..24].copy_from_slice(&id.to_le_bytes());
    h
}

/// One record (length + CRC prefix included).
pub fn encode_record(key: &Key, entry: &Entry) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&key.0.to_le_bytes());
    body.extend_from_slice(&(entry.is_ok() as u32).to_le_bytes());
    for k in key.1 {
        body.extend_from_slice(&k.to_le_bytes());
    }
    match entry {
        Ok(Record { modules: mods, subgroup_size }) => {
            body.extend_from_slice(&subgroup_size.to_le_bytes());
            body.extend_from_slice(&(mods.len() as u32).to_le_bytes());
            for m in mods {
                body.extend_from_slice(&(m.len() as u32).to_le_bytes());
                for w in m {
                    body.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        Err(e) => body.extend_from_slice(e.as_bytes()),
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&hamlet_vk::compile_pool::crc32(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn decode_body(b: &[u8]) -> Option<(Key, Entry)> {
    let u32_at = |o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    let kind = u32_at(0)?;
    let ok = u32_at(4)?;
    let mut key = [0u64; 4];
    for (i, k) in key.iter_mut().enumerate() {
        *k = u64::from_le_bytes(b.get(8 + 8 * i..16 + 8 * i)?.try_into().ok()?);
    }
    let mut o = 40;
    let entry = if ok == 1 {
        let subgroup_size = u32_at(o)?;
        o += 4;
        let n = u32_at(o)? as usize;
        o += 4;
        let mut mods = Vec::with_capacity(n.min(4));
        for _ in 0..n {
            let w = u32_at(o)? as usize;
            o += 4;
            let bytes = b.get(o..o.checked_add(w.checked_mul(4)?)?)?;
            mods.push(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect());
            o += w * 4;
        }
        Ok(Record { modules: mods, subgroup_size })
    } else {
        Err(String::from_utf8_lossy(&b[o..]).into_owned())
    };
    Some(((kind, key), entry))
}

/// Records of a pack file and the length of its valid prefix (`None` = header mismatch).
pub fn scan(file: &[u8], id: u64) -> Option<(HashMap<Key, Entry>, usize)> {
    if file.len() < HEADER || file[..HEADER] != header(id) {
        return None;
    }
    let mut map = HashMap::new();
    let mut o = HEADER;
    while o + 8 <= file.len() {
        let len = u32::from_le_bytes(file[o..o + 4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(file[o + 4..o + 8].try_into().unwrap());
        let Some(body) = file.get(o + 8..o + 8 + len) else { break };
        if hamlet_vk::compile_pool::crc32(body) != crc {
            break;
        }
        let Some((k, e)) = decode_body(body) else { break };
        map.insert(k, e);
        o += 8 + len;
    }
    Some((map, o))
}

/// Walk the records of the pack at `path` without loading their bodies: `(key, ok, record
/// offset, body length)` per record and the length of the well-formed prefix. The header's
/// compiler id is not checked and any format of [`KEY_LISTABLE_FORMATS`] is accepted (`None`
/// only when the file is not such a pack), so the keys of a pack written by another compiler
/// build or an older format can be listed (`hamlet-cli warm --seed`).
pub fn scan_keys(path: &Path) -> Option<(Vec<(Key, bool, u64, u32)>, u64)> {
    use std::io::Read;
    let mut f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let total = f.get_ref().metadata().ok()?.len();
    let mut head = [0u8; HEADER];
    f.read_exact(&mut head).ok()?;
    let format = u32::from_le_bytes(head[8..12].try_into().unwrap());
    if &head[..8] != MAGIC || !KEY_LISTABLE_FORMATS.contains(&format) || head[12..16] != KIND_SPIRV.to_le_bytes() {
        return None;
    }
    let mut out = Vec::new();
    let mut o = HEADER as u64;
    loop {
        // length, CRC, then kind, ok and the four key words of the body.
        let mut pre = [0u8; 48];
        if o + 48 > total || f.read_exact(&mut pre).is_err() {
            break;
        }
        let len = u32::from_le_bytes(pre[0..4].try_into().unwrap());
        if len < 40 || o + 8 + len as u64 > total {
            break;
        }
        let u = |at: usize| u32::from_le_bytes(pre[at..at + 4].try_into().unwrap());
        let mut key = [0u64; 4];
        for (i, k) in key.iter_mut().enumerate() {
            *k = u64::from_le_bytes(pre[16 + 8 * i..24 + 8 * i].try_into().unwrap());
        }
        out.push(((u(8), key), u(12) == 1, o, len));
        if f.seek_relative(len as i64 - 40).is_err() {
            break;
        }
        o += 8 + len as u64;
    }
    Some((out, o))
}

/// The pack of this compiler build. Only the keys are held in memory; a record's body is read
/// (and its CRC checked) when it is looked up. Before m6 p3g every module of the pack stayed
/// in memory for the whole run (2.6 GiB for a warm pack).
pub struct SpirvDisk {
    path: PathBuf,
    /// Key -> `(record offset, body length)`.
    index: HashMap<Key, (u64, u32)>,
    file: Option<std::fs::File>,
    /// Append position (end of the last well-formed record).
    end: u64,
    pub hits: AtomicU64,
    pub stores: AtomicU64,
}

impl SpirvDisk {
    /// Open (or create) the pack in `dir` for the active [`current_compiler_id`].
    pub fn open(dir: &Path) -> Option<Self> {
        Self::open_with_id(dir, current_compiler_id())
    }

    /// Open (or create) the pack in `dir` for an explicit compiler/variant `id`.
    pub fn open_with_id(dir: &Path, id: u64) -> Option<Self> {
        let path = dir.join(format!("{id:016x}.pack"));
        std::fs::create_dir_all(dir).ok()?;
        let t = std::time::Instant::now();
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        // A header from another compiler build (or no file) starts the pack over.
        let header_ok = std::fs::File::open(&path)
            .ok()
            .and_then(|mut f| {
                use std::io::Read;
                let mut h = [0u8; HEADER];
                f.read_exact(&mut h).ok().map(|_| h == header(id))
            })
            .unwrap_or(false);
        let (records, valid) = if header_ok { scan_keys(&path).unwrap_or((Vec::new(), 0)) } else { (Vec::new(), 0) };
        let mut f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path).ok()?;
        let end = if valid == 0 {
            f.set_len(0).ok()?;
            f.write_all(&header(id)).ok()?;
            HEADER as u64
        } else {
            if valid < size {
                eprintln!("[hamlet-d3d12x] SPIR-V cache: torn tail truncated ({size} -> {valid} bytes)");
                f.set_len(valid).ok()?;
            }
            valid
        };
        f.seek(SeekFrom::End(0)).ok()?;
        let index: HashMap<Key, (u64, u32)> = records.into_iter().map(|(k, _, o, l)| (k, (o, l))).collect();
        eprintln!(
            "[hamlet-d3d12x] SPIR-V cache {}: {} entries, {} KiB, indexed in {:.1} ms",
            path.display(),
            index.len(),
            end >> 10,
            t.elapsed().as_secs_f64() * 1e3
        );
        Some(Self { path, index, file: Some(f), end, hits: AtomicU64::new(0), stores: AtomicU64::new(0) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn contains(&self, key: &Key) -> bool {
        self.index.contains_key(key)
    }

    /// Read and decode the record of `key` (`None`: not stored, unreadable, or its CRC fails).
    pub fn get(&mut self, key: &Key) -> Option<Entry> {
        use std::io::Read;
        let &(off, len) = self.index.get(key)?;
        let f = self.file.as_mut()?;
        let mut rec = vec![0u8; 8 + len as usize];
        let read = f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut rec));
        // Appends go to the end whatever happened to the read.
        let _ = f.seek(SeekFrom::End(0));
        read.ok()?;
        let crc = u32::from_le_bytes(rec[4..8].try_into().unwrap());
        if u32::from_le_bytes(rec[0..4].try_into().unwrap()) != len || hamlet_vk::compile_pool::crc32(&rec[8..]) != crc {
            return None;
        }
        let (k, e) = decode_body(&rec[8..])?;
        if k != *key {
            return None;
        }
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(e)
    }

    /// Append `entry` (no-op if `key` is already stored).
    pub fn put(&mut self, key: Key, entry: &Entry) {
        if self.index.contains_key(&key) {
            return;
        }
        let rec = encode_record(&key, entry);
        let Some(f) = self.file.as_mut() else { return };
        if f.seek(SeekFrom::End(0)).and_then(|_| f.write_all(&rec)).is_err() {
            eprintln!("[hamlet-d3d12x] SPIR-V cache {} not writable; stops recording", self.path.display());
            self.file = None;
            return;
        }
        self.stores.fetch_add(1, Ordering::Relaxed);
        self.index.insert(key, (self.end, rec.len() as u32 - 8));
        self.end += rec.len() as u64;
    }
}

/// Process-wide packs keyed by explicit compiler/variant `id` (`None` = disk caches off).
/// Keying by explicit `id` ensures a concurrent runtime mode switch cannot read or write
/// across `.pack` files while a shader compile is in flight.
fn with_global_pack_for_id<R>(id: u64, f: impl FnOnce(&mut SpirvDisk) -> R) -> Option<R> {
    #[cfg(test)]
    {
        // Unit tests always compile, unless the test routed this thread to its own packs.
        TEST_PACKS.with(|t| {
            let mut t = t.borrow_mut();
            let (dir, packs) = t.as_mut()?;
            packs.entry(id).or_insert_with(|| SpirvDisk::open_with_id(dir, id)).as_mut().map(f)
        })
    }
    #[cfg(not(test))]
    {
        static PACKS: OnceLock<Mutex<HashMap<u64, Option<SpirvDisk>>>> = OnceLock::new();
        let dir = hamlet_vk::compile_pool::cache_dir()?;
        let mut map = PACKS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|p| p.into_inner());
        let slot = map.entry(id).or_insert_with(|| SpirvDisk::open_with_id(&dir.join("spirv"), id));
        slot.as_mut().map(f)
    }
}

#[cfg(test)]
thread_local! {
    /// [`TestPackDir`]: the directory and the packs opened in it for this test thread.
    static TEST_PACKS: std::cell::RefCell<Option<(PathBuf, HashMap<u64, Option<SpirvDisk>>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Test-only: while alive, this thread's global-pack calls ([`lookup_for_compiler_id`],
/// [`store_for_compiler_id`], ...) use packs in `dir`, so a test can exercise the compile caches'
/// disk-hit paths.
#[cfg(test)]
pub(crate) struct TestPackDir;

#[cfg(test)]
impl TestPackDir {
    pub(crate) fn set(dir: &Path) -> Self {
        TEST_PACKS.with(|t| *t.borrow_mut() = Some((dir.to_path_buf(), HashMap::new())));
        Self
    }
}

#[cfg(test)]
impl Drop for TestPackDir {
    fn drop(&mut self) {
        TEST_PACKS.with(|t| *t.borrow_mut() = None);
    }
}

/// Look `key` up in the global pack matching explicit `id`.
pub fn lookup_for_compiler_id(id: u64, key: &Key) -> Option<Entry> {
    with_global_pack_for_id(id, |d| d.get(key)).flatten()
}

/// Whether the global pack matching explicit `id` is open and readable.
pub fn is_readable_for_compiler_id(id: u64) -> bool {
    with_global_pack_for_id(id, |d| d.file.is_some()).unwrap_or(false)
}

/// Whether the global pack matching explicit `id` holds `key` (no read).
pub fn contains_for_compiler_id(id: u64, key: &Key) -> bool {
    with_global_pack_for_id(id, |d| d.contains(key)).unwrap_or(false)
}

/// Store `entry` in the global pack matching explicit `id`.
pub fn store_for_compiler_id(id: u64, key: Key, entry: &Entry) {
    let _ = with_global_pack_for_id(id, |d| d.put(key, entry));
}

/// Look `key` up in the global pack matching the active [`hamlet_spv::codegen_variant`].
pub fn lookup(key: &Key) -> Option<Entry> {
    lookup_for_compiler_id(current_compiler_id(), key)
}

/// Whether the global pack matching the active [`hamlet_spv::codegen_variant`] is open and readable.
pub fn is_readable() -> bool {
    is_readable_for_compiler_id(current_compiler_id())
}

/// Whether the global pack matching the active [`hamlet_spv::codegen_variant`] holds `key` (no read).
pub fn contains(key: &Key) -> bool {
    contains_for_compiler_id(current_compiler_id(), key)
}

/// Store `entry` in the global pack matching the active [`hamlet_spv::codegen_variant`].
pub fn store(key: Key, entry: &Entry) {
    store_for_compiler_id(current_compiler_id(), key, entry);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_and_a_torn_tail_is_dropped() {
        let id = 0x1234;
        let a: Key = (KIND_GRAPHICS, [1, 2, 0, 0]);
        let b: Key = (KIND_COMPUTE, [3, 4, 5, 6]);
        let ea: Entry = Ok(Record { modules: vec![vec![0x0723_0203, 7, 8], vec![9]], subgroup_size: 0 });
        let eb: Entry = Err("CS: unimplemented".into());
        let mut file = header(id).to_vec();
        file.extend(encode_record(&a, &ea));
        let good = file.len();
        file.extend(encode_record(&b, &eb));
        let full = file.len();
        let (m, valid) = scan(&file, id).unwrap();
        assert_eq!(valid, full);
        assert_eq!(m.get(&a), Some(&ea));
        assert_eq!(m.get(&b), Some(&eb));
        // Torn second record.
        let (m, valid) = scan(&file[..full - 3], id).unwrap();
        assert_eq!((m.len(), valid), (1, good));
        // Flipped byte in the second record: CRC stops the scan there.
        let mut bad = file.clone();
        bad[good + 12] ^= 0x40;
        assert_eq!(scan(&bad, id).unwrap().1, good);
        // Another compiler build.
        assert!(scan(&file, id + 1).is_none());
    }

    #[test]
    fn pack_file_persists_across_opens() {
        let dir = std::env::temp_dir().join(format!("hamlet-spirv-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let k: Key = (KIND_COMPUTE, [9, 9, 9, 0]);
        let k2: Key = (KIND_MESH, [1, 2, 3, 4]);
        let big: Entry = Ok(Record { modules: vec![(0..5000u32).collect(), vec![7]], subgroup_size: 64 });
        let small = || Ok(Record { modules: vec![vec![1, 2, 3]], subgroup_size: 64 });
        {
            let mut d = SpirvDisk::open(&dir).unwrap();
            assert!(d.get(&k).is_none());
            d.put(k, &small());
            // A record is readable right after it was appended, and appends still land at the end.
            assert_eq!(d.get(&k), Some(small()));
            d.put(k2, &big);
            d.put(k2, &Err("ignored: already stored".into()));
            assert_eq!(d.get(&k2), Some(big.clone()));
            assert_eq!(d.len(), 2);
        }
        let mut d = SpirvDisk::open(&dir).unwrap();
        assert_eq!((d.len(), d.contains(&k), d.contains(&k2)), (2, true, true));
        assert_eq!(d.get(&k), Some(small()));
        assert_eq!(d.get(&k2), Some(big));
        // The key walk lists both records without their bodies.
        let (keys, valid) = scan_keys(d.path()).unwrap();
        assert_eq!(keys.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(), vec![(k, true), (k2, true)]);
        assert_eq!(valid, std::fs::metadata(d.path()).unwrap().len());
        // A torn tail is cut off on the next open; a flipped byte fails that record only.
        let path = d.path().to_path_buf();
        drop(d);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER + 8 + 44] ^= 0x10;
        bytes.truncate(bytes.len() - 5);
        std::fs::write(&path, &bytes).unwrap();
        let mut d = SpirvDisk::open(&dir).unwrap();
        assert_eq!((d.len(), d.contains(&k2)), (1, false));
        assert_eq!(d.get(&k), None, "CRC failure reads as a miss");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn subgroup_size_survives_a_pack_save_and_load() {
        let dir = std::env::temp_dir().join(format!("hamlet-spirv-sg-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cs: Key = (KIND_COMPUTE, [1, 0, 8 | 6 << 21 | 1 << 42, 0]);
        let ms: Key = (KIND_MESH, [2, 3, 0, 0]);
        let gfx: Key = (KIND_GRAPHICS, [4, 5, 0, 0]);
        let cs_rec = Record { modules: vec![vec![0x0723_0203, 1]], subgroup_size: 32 };
        let ms_rec = Record { modules: vec![vec![0x0723_0203, 2], vec![]], subgroup_size: 64 };
        let gfx_rec = Record { modules: vec![vec![3], vec![4]], subgroup_size: 0 };
        {
            let mut d = SpirvDisk::open_with_id(&dir, 0x5157).unwrap();
            d.put(cs, &Ok(cs_rec.clone()));
            d.put(ms, &Ok(ms_rec.clone()));
            d.put(gfx, &Ok(gfx_rec.clone()));
        }
        let mut d = SpirvDisk::open_with_id(&dir, 0x5157).unwrap();
        assert_eq!(d.get(&cs), Some(Ok(cs_rec)));
        assert_eq!(d.get(&ms), Some(Ok(ms_rec)));
        assert_eq!(d.get(&gfx), Some(Ok(gfx_rec)));
        drop(d);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_format_1_pack_is_started_over_but_its_keys_stay_listable() {
        let dir = std::env::temp_dir().join(format!("hamlet-spirv-v1-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let id = 0x7777u64;
        let path = dir.join(format!("{id:016x}.pack"));
        // Format-1 header and one format-1 record (no subgroup size word).
        let mut h = header(id);
        h[8..12].copy_from_slice(&1u32.to_le_bytes());
        let mut body = Vec::new();
        for w in [KIND_COMPUTE, 1] {
            body.extend_from_slice(&w.to_le_bytes());
        }
        for k in [9u64, 8, 7, 0] {
            body.extend_from_slice(&k.to_le_bytes());
        }
        for w in [1u32, 2, 0x0723_0203, 5] {
            body.extend_from_slice(&w.to_le_bytes());
        }
        let mut file = h.to_vec();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&hamlet_vk::compile_pool::crc32(&body).to_le_bytes());
        file.extend_from_slice(&body);
        std::fs::write(&path, &file).unwrap();
        // `warm --seed` lists the keys of older packs.
        let (keys, _) = scan_keys(&path).expect("format-1 keys listable");
        assert_eq!(keys.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(), vec![((KIND_COMPUTE, [9, 8, 7, 0]), true)]);
        // Its records are never decoded as format 2: the pack starts over.
        assert!(scan(&file, id).is_none());
        let d = SpirvDisk::open_with_id(&dir, id).unwrap();
        assert!(d.is_empty());
        drop(d);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
