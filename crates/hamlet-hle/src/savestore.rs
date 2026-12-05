//! Disk store behind `XGameSave`: one checksummed file per container.
//!
//! * Root: `HAMLET_SAVE_DIR` (default `D:\gw\hamlet\runtime-data\saves`), then
//!   `<xuid 16 hex>\<scid>\<escaped container>.hgs`. Both identities are Hamlet's own.
//! * Mode: `HAMLET_SAVE_MODE` = `persist` (load at provider init, write through on every
//!   commit and delete), `memory` (nothing on disk; needed by runs that replay the first-run
//!   wizard), `readonly` (load, never write). Unset: `persist` (unit tests: `memory`).
//! * Format `HGS1`, little endian: magic, `u32 version = 1`, `u32 len + display name`,
//!   `i64 last_modified (unix s)`, `u32 blob_count`, per blob `u32 len + name, u32 len + data`,
//!   trailer `u64 fnv1a64` over everything before it.
//! * Commit: write `<name>.hgs.tmp` + `sync_all`, rename an existing `<name>.hgs` to
//!   `<name>.hgs.prev` (one generation kept), rename the temp file to `<name>.hgs`.
//! * Load: every `*.hgs` is checked (magic, version, checksum, lengths); a bad file falls back
//!   to its `.prev`. `*.tmp` files are ignored.
//! * Isolation: a root under the title's folder, under `%LOCALAPPDATA%\Packages`, under a
//!   `data-pristine*` folder or equal to `HAMLET_PLS_DIR` is refused (the store falls back to
//!   `memory` and says why).

use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 4] = b"HGS1";
pub const VERSION: u32 = 1;
pub const DEFAULT_ROOT: &str = r"D:\gw\hamlet\runtime-data\saves";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveMode {
    Persist,
    Memory,
    ReadOnly,
}

impl SaveMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "persist" => Some(Self::Persist),
            "memory" => Some(Self::Memory),
            "readonly" | "read-only" => Some(Self::ReadOnly),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Persist => "persist",
            Self::Memory => "memory",
            Self::ReadOnly => "readonly",
        }
    }
}

/// One container as stored: blobs sorted by name.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StoredContainer {
    pub display_name: String,
    pub last_modified: i64,
    pub blobs: Vec<(String, Vec<u8>)>,
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn serialize(c: &StoredContainer) -> Vec<u8> {
    let mut v = Vec::with_capacity(64 + c.blobs.iter().map(|(n, d)| 8 + n.len() + d.len()).sum::<usize>());
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    put_bytes(&mut v, c.display_name.as_bytes());
    v.extend_from_slice(&c.last_modified.to_le_bytes());
    let mut blobs: Vec<&(String, Vec<u8>)> = c.blobs.iter().collect();
    blobs.sort_by(|a, b| a.0.cmp(&b.0));
    v.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for (n, d) in blobs {
        put_bytes(&mut v, n.as_bytes());
        put_bytes(&mut v, d);
    }
    let sum = fnv1a64(&v);
    v.extend_from_slice(&sum.to_le_bytes());
    v
}

fn put_bytes(v: &mut Vec<u8>, b: &[u8]) {
    v.extend_from_slice(&(b.len() as u32).to_le_bytes());
    v.extend_from_slice(b);
}

pub fn deserialize(bytes: &[u8]) -> Result<StoredContainer, String> {
    if bytes.len() < 4 + 4 + 4 + 8 + 4 + 8 {
        return Err(format!("{} bytes is too short", bytes.len()));
    }
    let (body, trailer) = bytes.split_at(bytes.len() - 8);
    let want = u64::from_le_bytes(trailer.try_into().unwrap());
    if fnv1a64(body) != want {
        return Err("checksum mismatch".into());
    }
    if &body[..4] != MAGIC {
        return Err("bad magic".into());
    }
    let mut r = Reader { b: body, pos: 4 };
    let version = r.u32()?;
    if version != VERSION {
        return Err(format!("version {version}"));
    }
    let display_name = String::from_utf8(r.bytes()?.to_vec()).map_err(|_| "display name is not UTF-8")?;
    let last_modified = i64::from_le_bytes(r.take(8)?.try_into().unwrap());
    let n = r.u32()? as usize;
    let mut blobs = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let name = String::from_utf8(r.bytes()?.to_vec()).map_err(|_| "blob name is not UTF-8")?;
        let data = r.bytes()?.to_vec();
        blobs.push((name, data));
    }
    if r.pos != body.len() {
        return Err(format!("{} trailing bytes", body.len() - r.pos));
    }
    Ok(StoredContainer { display_name, last_modified, blobs })
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("truncated")?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()? as usize;
        self.take(n)
    }
}

/// File-name form of a container name: `[A-Za-z0-9._-]` kept, every other byte `%XX`.
pub fn escape_name(name: &str) -> String {
    let mut s = String::with_capacity(name.len());
    for &b in name.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    s
}

pub fn unescape_name(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Path components compared case-insensitively (Windows paths).
fn norm(p: &Path) -> String {
    let s = p.to_string_lossy().replace('/', "\\").to_ascii_lowercase();
    s.trim_end_matches('\\').to_string()
}

fn is_under(p: &Path, root: &Path) -> bool {
    let (p, r) = (norm(p), norm(root));
    !r.is_empty() && (p == r || p.starts_with(&(r + "\\")))
}

/// Why `root` must not hold saves, if it must not.
pub fn isolation_problem(root: &Path, title_dir: Option<&Path>, pls_dir: Option<&Path>, local_app_data: Option<&Path>) -> Option<String> {
    if let Some(t) = title_dir
        && is_under(root, t)
    {
        return Some("save root lies inside the title's folder".into());
    }
    if let Some(l) = local_app_data
        && is_under(root, &l.join("Packages"))
    {
        return Some("save root lies under %LOCALAPPDATA%\\Packages".into());
    }
    if let Some(p) = pls_dir
        && norm(root) == norm(p)
    {
        return Some("save root equals HAMLET_PLS_DIR".into());
    }
    if norm(root).split('\\').any(|c| c.starts_with("data-pristine")) {
        return Some("save root lies inside a pristine data folder".into());
    }
    None
}

/// The store for one `(xuid, scid)`.
#[derive(Debug, Clone)]
pub struct SaveStore {
    dir: PathBuf,
    mode: SaveMode,
}

/// What a load found.
#[derive(Debug, Default)]
pub struct LoadReport {
    pub containers: Vec<(String, StoredContainer)>,
    pub bytes: u64,
    /// Files that failed their checks (and whether `.prev` replaced them).
    pub notes: Vec<String>,
}

impl SaveStore {
    /// `root\<xuid>\<scid>`.
    pub fn new(root: &Path, xuid: u64, scid: &str, mode: SaveMode) -> Self {
        let scid = if scid.is_empty() { "default".to_string() } else { escape_name(scid) };
        Self { dir: root.join(format!("{xuid:016x}")).join(scid), mode }
    }

    /// From `HAMLET_SAVE_DIR` / `HAMLET_SAVE_MODE`, with the isolation guard. The second value
    /// says why the mode was forced to `memory`, if it was.
    pub fn from_env(xuid: u64, scid: &str, title_dir: Option<&Path>) -> (Self, Option<String>) {
        let default_mode = if cfg!(test) { SaveMode::Memory } else { SaveMode::Persist };
        let mut note = None;
        let mut mode = match std::env::var("HAMLET_SAVE_MODE") {
            Ok(v) => SaveMode::parse(&v).unwrap_or_else(|| {
                note = Some(format!("HAMLET_SAVE_MODE={v:?} not understood"));
                SaveMode::Memory
            }),
            Err(_) => default_mode,
        };
        let root = std::env::var_os("HAMLET_SAVE_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(DEFAULT_ROOT));
        let pls = std::env::var_os("HAMLET_PLS_DIR").map(PathBuf::from);
        let lad = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        if mode != SaveMode::Memory
            && let Some(why) = isolation_problem(&root, title_dir, pls.as_deref(), lad.as_deref())
        {
            note = Some(why);
            mode = SaveMode::Memory;
        }
        (Self::new(&root, xuid, scid, mode), note)
    }

    pub fn mode(&self) -> SaveMode {
        self.mode
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn file(&self, name: &str, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{ext}", escape_name(name)))
    }

    /// Every stored container (none in `memory` mode).
    pub fn load_all(&self) -> LoadReport {
        let mut rep = LoadReport::default();
        if self.mode == SaveMode::Memory {
            return rep;
        }
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return rep };
        let mut files: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.sort();
        for f in files {
            if f.extension().and_then(|e| e.to_str()) != Some("hgs") {
                continue; // .tmp, .prev and anything else
            }
            let Some(name) = f.file_stem().and_then(|s| s.to_str()).and_then(unescape_name) else { continue };
            let read = |p: &Path| std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| deserialize(&b).map(|c| (c, b.len() as u64)));
            match read(&f) {
                Ok((c, n)) => {
                    rep.bytes += n;
                    rep.containers.push((name, c));
                }
                Err(e) => {
                    let prev = self.file(&name, "hgs.prev");
                    match read(&prev) {
                        Ok((c, n)) => {
                            rep.notes.push(format!("{name:?}: {e}; using .prev"));
                            rep.bytes += n;
                            rep.containers.push((name, c));
                        }
                        Err(e2) => rep.notes.push(format!("{name:?}: {e}; .prev unusable ({e2}); skipped")),
                    }
                }
            }
        }
        rep
    }

    /// Write `c` atomically (`persist` only; other modes do nothing).
    pub fn persist(&self, name: &str, c: &StoredContainer) -> std::io::Result<()> {
        if self.mode != SaveMode::Persist {
            return Ok(());
        }
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.file(name, "hgs.tmp");
        let fin = self.file(name, "hgs");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&serialize(c))?;
            f.sync_all()?;
        }
        if fin.exists() {
            std::fs::rename(&fin, self.file(name, "hgs.prev"))?;
        }
        std::fs::rename(&tmp, &fin)
    }

    /// `DeleteContainer`: remove `.hgs`, keep `.prev` (`persist` only).
    pub fn remove(&self, name: &str) -> std::io::Result<()> {
        if self.mode != SaveMode::Persist {
            return Ok(());
        }
        match std::fs::remove_file(self.file(name, "hgs")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("hamlet-savestore-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn sample() -> StoredContainer {
        StoredContainer {
            display_name: "Player".into(),
            last_modified: 1_764_400_000,
            blobs: vec![("Save Game Header".into(), vec![7u8; 296]), ("Save Game Data".into(), (0..2012u32).map(|i| i as u8).collect())],
        }
    }

    #[test]
    fn format_round_trips_and_matches_the_expected_size() {
        let c = sample();
        let b = serialize(&c);
        // 4 magic + 4 version + (4 + 6) display + 8 time + 4 count
        // + (4 + 16 + 4 + 296) + (4 + 14 + 4 + 2012) + 8 checksum
        assert_eq!(b.len(), 4 + 4 + 10 + 8 + 4 + 320 + 2034 + 8);
        let mut back = deserialize(&b).unwrap();
        let mut want = c.clone();
        back.blobs.sort();
        want.blobs.sort();
        assert_eq!(back, want);
    }

    #[test]
    fn corruption_is_detected() {
        let mut b = serialize(&sample());
        b[40] ^= 1;
        assert!(deserialize(&b).unwrap_err().contains("checksum"));
        let b = serialize(&sample());
        assert!(deserialize(&b[..b.len() - 1]).is_err());
        assert!(deserialize(b"HGS1").is_err());
    }

    #[test]
    fn escaping_round_trips() {
        assert_eq!(escape_name("Player"), "Player");
        assert_eq!(escape_name("a b/c:d"), "a%20b%2Fc%3Ad");
        for n in ["Player", "a b/c:d", "ünï%", ".._-"] {
            assert_eq!(unescape_name(&escape_name(n)).as_deref(), Some(n));
        }
    }

    #[test]
    fn persist_load_and_prev_rollback() {
        let root = tmp_root("persist");
        let s = SaveStore::new(&root, 0x0009_0000_4841_4D4C, "00000000-0000-0000-0000-000048414d4c", SaveMode::Persist);
        assert!(s.dir().ends_with(r"0009000048414d4c\00000000-0000-0000-0000-000048414d4c"));
        let mut c = sample();
        s.persist("Player", &c).unwrap();
        c.last_modified += 1;
        c.blobs[0].1 = vec![9u8; 296];
        s.persist("Player", &c).unwrap();
        assert!(s.dir().join("Player.hgs.prev").exists());
        // A stale temp file is ignored.
        std::fs::write(s.dir().join("Ghost.hgs.tmp"), b"junk").unwrap();
        let rep = s.load_all();
        assert_eq!(rep.containers.len(), 1);
        assert_eq!(rep.containers[0].0, "Player");
        assert_eq!(rep.containers[0].1.last_modified, c.last_modified);
        assert!(rep.notes.is_empty());
        // A corrupt current file falls back to the previous generation.
        let f = s.dir().join("Player.hgs");
        let mut b = std::fs::read(&f).unwrap();
        b[20] ^= 0xFF;
        std::fs::write(&f, &b).unwrap();
        let rep = s.load_all();
        assert_eq!(rep.containers.len(), 1);
        assert_eq!(rep.containers[0].1.last_modified, c.last_modified - 1, "the .prev generation");
        assert!(rep.notes[0].contains(".prev"));
        // Delete removes the current file and keeps .prev.
        s.remove("Player").unwrap();
        assert!(!f.exists());
        assert!(s.dir().join("Player.hgs.prev").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn readonly_and_memory_never_write() {
        let root = tmp_root("ro");
        let w = SaveStore::new(&root, 1, "s", SaveMode::Persist);
        w.persist("A", &sample()).unwrap();
        let ro = SaveStore::new(&root, 1, "s", SaveMode::ReadOnly);
        assert_eq!(ro.load_all().containers.len(), 1);
        ro.persist("B", &sample()).unwrap();
        ro.remove("A").unwrap();
        assert!(!ro.dir().join("B.hgs").exists());
        assert!(ro.dir().join("A.hgs").exists());
        let mem = SaveStore::new(&root, 1, "s", SaveMode::Memory);
        assert!(mem.load_all().containers.is_empty());
        mem.persist("C", &sample()).unwrap();
        assert!(!mem.dir().join("C.hgs").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn isolation_guard_refuses_title_and_console_folders() {
        let title = Path::new(r"E:\Games\SomeTitle");
        let lad = Path::new(r"C:\Users\u\AppData\Local");
        let pls = Path::new(r"D:\gw\hamlet\runtime-data\pls");
        assert!(isolation_problem(Path::new(r"e:\games\sometitle\saves"), Some(title), None, None).is_some());
        assert!(isolation_problem(Path::new(r"C:\Users\u\AppData\Local\Packages\X\SystemAppData"), None, None, Some(lad)).is_some());
        assert!(isolation_problem(pls, None, Some(pls), None).is_some());
        assert!(isolation_problem(Path::new(r"C:\Users\u\AppData\Local\v\data-pristine\x"), None, None, Some(lad)).is_some());
        assert!(isolation_problem(Path::new(DEFAULT_ROOT), Some(title), Some(pls), Some(lad)).is_none());
        assert!(isolation_problem(Path::new(r"E:\Games\SomeTitleSaves"), Some(title), None, None).is_none(), "prefix of a name is not inside");
    }
}
