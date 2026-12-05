//! Clean-room Xbox Series X|S virtual drive remapper (`G:\` = title package root,
//! `T:\` = isolated title scratch/temp root) for Win32 file-API thunks.

use std::ffi::{CStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::Storage::FileSystem::{
    CreateDirectoryW, CreateFileW, DeleteFileW, FindFirstFileW, GetDiskFreeSpaceExW,
    GetFileAttributesExW, GetFileAttributesW, MoveFileExW, RemoveDirectoryW, SetFileAttributesW,
};

struct VfsMount {
    letter: u16, // uppercase ASCII letter ('G', 'T', ...)
    root: PathBuf,
}

static MOUNTS: OnceLock<Mutex<Vec<VfsMount>>> = OnceLock::new();

fn mounts() -> &'static Mutex<Vec<VfsMount>> {
    MOUNTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Mount an Xbox console drive letter (e.g. `'G'` for game root, `'T'` for temp scratch)
/// onto a host directory.
pub fn mount_drive(letter: char, root: PathBuf) {
    let upper = letter.to_ascii_uppercase() as u16;
    let _ = std::fs::create_dir_all(&root);
    let mut g = mounts().lock().unwrap();
    g.retain(|m| m.letter != upper);
    g.push(VfsMount { letter: upper, root });
}

/// Host directory a console drive letter is mounted on (`'G'` = the title's folder).
pub fn mount_root(letter: char) -> Option<PathBuf> {
    let upper = letter.to_ascii_uppercase() as u16;
    mounts().lock().unwrap_or_else(|p| p.into_inner()).iter().find(|m| m.letter == upper).map(|m| m.root.clone())
}

/// Whether a console drive letter is currently mounted.
pub fn is_mounted(letter: char) -> bool {
    let upper = letter.to_ascii_uppercase() as u16;
    mounts().lock().unwrap_or_else(|p| p.into_inner()).iter().any(|m| m.letter == upper)
}

fn read_wide(ptr: *const u16) -> Option<Vec<u16>> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 4096 {
        let ch = unsafe { *ptr.add(len) };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
}

/// If `wide` begins with a mounted drive prefix (`G:\`, `G:/`, `\\?\G:\`, etc.),
/// rewrite it to the corresponding host path (NUL-terminated UTF-16).
/// Returns `(rewritten_wide, Option<redacted_virtual_path>)`.
pub fn remap_wide_path(wide: &[u16]) -> (Vec<u16>, Option<String>) {
    // Strip optional \\?\ prefix for inspection
    let (prefix_len, tail) = if wide.len() >= 4
        && wide[0] == b'\\' as u16
        && wide[1] == b'\\' as u16
        && wide[2] == b'?' as u16
        && wide[3] == b'\\' as u16
    {
        (4usize, &wide[4..])
    } else {
        (0usize, wide)
    };

    if tail.len() >= 2 && tail[1] == b':' as u16 {
        let ch = tail[0];
        let upper = if (b'a' as u16..=b'z' as u16).contains(&ch) {
            ch - 32
        } else {
            ch
        };
        let rest_ok = tail.len() == 2
            || tail[2] == b'\\' as u16
            || tail[2] == b'/' as u16;
        if rest_ok {
            let root = {
                let g = mounts().lock().unwrap();
                g.iter().find(|m| m.letter == upper).map(|m| m.root.clone())
            };
            if let Some(root) = root {
                let rel_units = if tail.len() > 2 {
                    &tail[3..]
                } else {
                    &[]
                };
                let rel_str = String::from_utf16_lossy(rel_units).replace('/', "\\");
                let virt_label = format!("{}:\\{rel_str}", (upper as u8) as char);
                let host_path = if rel_str.is_empty() {
                    root
                } else {
                    root.join(&rel_str)
                };
                let mut out: Vec<u16> = Vec::new();
                if prefix_len > 0 {
                    out.extend_from_slice(&wide[..prefix_len]);
                }
                out.extend(host_path.as_os_str().encode_wide());
                out.push(0);
                return (out, Some(virt_label));
            }
        }
    }

    let mut orig = wide.to_vec();
    orig.push(0);
    (orig, None)
}

fn remap_ptr(ptr: *const u16, api: &str) -> Option<Vec<u16>> {
    let raw = read_wide(ptr)?;
    let (mapped, virt) = remap_wide_path(&raw);
    if let Some(v) = virt {
        crate::boot::record_dynamic_load(format!("VFS {api}({v})"));
    }
    Some(mapped)
}

pub unsafe extern "system" fn hook_create_file_w(
    file_name: *const u16,
    access: u32,
    share: u32,
    sec: *const c_void,
    disp: u32,
    flags: u32,
    template: HANDLE,
) -> HANDLE {
    if let Some(raw) = read_wide(file_name) {
        let (mapped, virt) = remap_wide_path(&raw);
        let h = unsafe {
            CreateFileW(mapped.as_ptr(), access, share, sec as _, disp, flags, template)
        };
        let ok = h != windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        if let Some(v) = virt {
            crate::boot::record_dynamic_load(format!("VFS CreateFileW({v}) ok={ok}"));
        } else {
            let s = String::from_utf16_lossy(&raw);
            let tail = s.rsplit(['\\', '/']).next().unwrap_or(&s);
            let prefix: String = s.chars().take(3).collect();
            crate::boot::record_dynamic_load(format!("HOST CreateFileW({prefix}...\\{tail}) ok={ok}"));
        }
        return h;
    }
    unsafe { CreateFileW(file_name, access, share, sec as _, disp, flags, template) }
}

pub unsafe extern "system" fn hook_create_directory_w(
    path: *const u16,
    sec: *const c_void,
) -> i32 {
    if let Some(w) = remap_ptr(path, "CreateDirectoryW") {
        return unsafe { CreateDirectoryW(w.as_ptr(), sec as _) };
    }
    unsafe { CreateDirectoryW(path, sec as _) }
}

pub unsafe extern "system" fn hook_delete_file_w(path: *const u16) -> i32 {
    if let Some(w) = remap_ptr(path, "DeleteFileW") {
        return unsafe { DeleteFileW(w.as_ptr()) };
    }
    unsafe { DeleteFileW(path) }
}

pub unsafe extern "system" fn hook_remove_directory_w(path: *const u16) -> i32 {
    if let Some(w) = remap_ptr(path, "RemoveDirectoryW") {
        return unsafe { RemoveDirectoryW(w.as_ptr()) };
    }
    unsafe { RemoveDirectoryW(path) }
}

fn short_host_label(raw: &[u16]) -> String {
    let s = String::from_utf16_lossy(raw);
    let tail = s.rsplit(['\\', '/']).next().unwrap_or(&s);
    let prefix: String = s.chars().take(3).collect();
    format!("{prefix}...\\{tail}")
}

static PRIVATE_WORDS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

/// Register a host directory (and optionally a file stem) whose names must never appear in
/// logs or reports: every component of `dir` and `stem` become redaction words.
pub fn add_private_path(dir: &std::path::Path, stem: Option<&str>) {
    let mut words = PRIVATE_WORDS.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
    let components = dir.components().filter_map(|c| match c {
        std::path::Component::Normal(os) => Some(os.to_string_lossy().to_lowercase()),
        _ => None,
    });
    for w in components.chain(stem.map(str::to_lowercase)) {
        if !w.is_empty() && !words.contains(&w) {
            words.push(w);
        }
    }
}

fn strip_prefix_ci<'a>(path: &'a str, root: &str) -> Option<&'a str> {
    let root = root.trim_end_matches(['\\', '/']);
    if root.is_empty() || path.len() < root.len() || !path.is_char_boundary(root.len()) {
        return None;
    }
    let (head, rest) = path.split_at(root.len());
    if !head.eq_ignore_ascii_case(root) {
        return None;
    }
    match rest.chars().next() {
        None => Some(""),
        Some('\\' | '/') => Some(&rest[1..]),
        Some(_) => None,
    }
}

/// Rewrite a host path for logs and reports so it shows the whole lookup pattern without
/// revealing private directory names: mounted roots become their console drive (`G:\`, `T:\`),
/// the persistent-local-storage root becomes `<PLS>\`, and any remaining component that matches
/// a registered private word becomes `<dir>`.
pub fn redact_host_path(path: &str) -> String {
    let path = path.strip_prefix(r"\\?\").unwrap_or(path).replace('/', "\\");
    let roots: Vec<(String, String)> = {
        let g = mounts().lock().unwrap_or_else(|p| p.into_inner());
        g.iter()
            .map(|m| (format!("{}:", (m.letter as u8) as char), m.root.to_string_lossy().into_owned()))
            .collect()
    };
    for (label, root) in &roots {
        if let Some(rest) = strip_prefix_ci(&path, root) {
            return format!("{label}\\{}", redact_private_words(rest));
        }
    }
    if let Some(rest) = strip_prefix_ci(&path, crate::xgrt::persistent_local_storage_dir()) {
        return format!("<PLS>\\{}", redact_private_words(rest));
    }
    redact_private_words(&path)
}

/// Replace every path component that matches a registered private word with `<dir>`.
fn redact_private_words(path: &str) -> String {
    let words = PRIVATE_WORDS
        .get()
        .map(|w| w.lock().unwrap_or_else(|p| p.into_inner()).clone())
        .unwrap_or_default();
    path.split('\\')
        .map(|component| {
            let lower = component.to_lowercase();
            let private = words.iter().any(|w| lower == *w || (w.len() >= 4 && lower.contains(w.as_str())));
            if private { "<dir>" } else { component }
        })
        .collect::<Vec<_>>()
        .join("\\")
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> u32;
    fn SetLastError(code: u32);
}

pub unsafe extern "system" fn hook_find_first_file_w(
    path: *const u16,
    find_data: *mut c_void,
) -> HANDLE {
    static SITE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if let Some(raw) = read_wide(path) {
        let (mapped, virt) = remap_wide_path(&raw);
        let h = unsafe { FindFirstFileW(mapped.as_ptr(), find_data as _) };
        let err = unsafe { GetLastError() };
        let ok = h != windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        // The whole pattern matters for diagnosing a failed enumeration, so log it in full
        // (redacted) rather than as the drive-and-leaf short label.
        let full = virt.clone().unwrap_or_else(|| redact_host_path(&String::from_utf16_lossy(&raw)));
        if ok {
            let label = virt.unwrap_or_else(|| short_host_label(&raw));
            crate::boot::record_dynamic_load(format!("FindFirstFileW({label}) ok=true"));
        } else {
            crate::boot::record_dynamic_load(format!("FindFirstFileW({full}) ok=false err={err}"));
        }
        crate::callstats::event_limited(&SITE, 64, || format!("FindFirstFileW({full}) ok={ok} err={}", if ok { 0 } else { err }));
        unsafe { SetLastError(err) };
        return h;
    }
    unsafe { FindFirstFileW(path, find_data as _) }
}

pub unsafe extern "system" fn hook_get_file_attributes_w(path: *const u16) -> u32 {
    if let Some(raw) = read_wide(path) {
        let (mapped, virt) = remap_wide_path(&raw);
        let a = unsafe { GetFileAttributesW(mapped.as_ptr()) };
        let label = virt.unwrap_or_else(|| short_host_label(&raw));
        crate::boot::record_dynamic_load(format!("GetFileAttributesW({label}) attr=0x{a:x}"));
        return a;
    }
    unsafe { GetFileAttributesW(path) }
}

pub unsafe extern "system" fn hook_get_file_attributes_a(path: *const u8) -> u32 {
    if path.is_null() {
        return u32::MAX;
    }
    let s = unsafe { CStr::from_ptr(path as *const i8) }.to_string_lossy();
    let wide: Vec<u16> = s.encode_utf16().collect();
    let (mapped, virt) = remap_wide_path(&wide);
    let a = unsafe { GetFileAttributesW(mapped.as_ptr()) };
    let label = virt.unwrap_or_else(|| short_host_label(&wide));
    crate::boot::record_dynamic_load(format!("GetFileAttributesA({label}) attr=0x{a:x}"));
    a
}

pub unsafe extern "system" fn hook_get_file_attributes_ex_w(
    path: *const u16,
    info_level: i32,
    info: *mut c_void,
) -> i32 {
    if let Some(raw) = read_wide(path) {
        let (mapped, virt) = remap_wide_path(&raw);
        let ok = unsafe { GetFileAttributesExW(mapped.as_ptr(), info_level, info) };
        let label = virt.unwrap_or_else(|| short_host_label(&raw));
        crate::boot::record_dynamic_load(format!("GetFileAttributesExW({label}) ok={ok}"));
        return ok;
    }
    unsafe { GetFileAttributesExW(path, info_level, info) }
}

pub unsafe extern "system" fn hook_set_file_attributes_w(path: *const u16, attrs: u32) -> i32 {
    if let Some(w) = remap_ptr(path, "SetFileAttributesW") {
        return unsafe { SetFileAttributesW(w.as_ptr(), attrs) };
    }
    unsafe { SetFileAttributesW(path, attrs) }
}

pub unsafe extern "system" fn hook_get_disk_free_space_ex_w(
    dir: *const u16,
    free_avail: *mut u64,
    total_bytes: *mut u64,
    total_free: *mut u64,
) -> i32 {
    if let Some(w) = remap_ptr(dir, "GetDiskFreeSpaceExW") {
        return unsafe { GetDiskFreeSpaceExW(w.as_ptr(), free_avail, total_bytes, total_free) };
    }
    unsafe { GetDiskFreeSpaceExW(dir, free_avail, total_bytes, total_free) }
}

pub unsafe extern "system" fn hook_move_file_ex_w(
    existing: *const u16,
    new_name: *const u16,
    flags: u32,
) -> i32 {
    let a = remap_ptr(existing, "MoveFileExW(src)");
    let b = remap_ptr(new_name, "MoveFileExW(dst)");
    let p_a = a.as_ref().map(|v| v.as_ptr()).unwrap_or(existing);
    let p_b = b.as_ref().map(|v| v.as_ptr()).unwrap_or(new_name);
    unsafe { MoveFileExW(p_a, p_b, flags) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remaps_console_g_and_t_drives() {
        mount_drive('G', PathBuf::from(r"D:\mock\game_root"));
        mount_drive('T', PathBuf::from(r"D:\mock\temp_root"));

        let input: Vec<u16> = r"G:\assets\common.rpf".encode_utf16().collect();
        let (out, label) = remap_wide_path(&input);
        let s = String::from_utf16_lossy(&out[..out.len() - 1]);
        assert_eq!(s, r"D:\mock\game_root\assets\common.rpf");
        assert_eq!(label.as_deref(), Some(r"G:\assets\common.rpf"));

        let t_in: Vec<u16> = r"t:/cache/shader.bin".encode_utf16().collect();
        let (t_out, t_label) = remap_wide_path(&t_in);
        let ts = String::from_utf16_lossy(&t_out[..t_out.len() - 1]);
        assert_eq!(ts, r"D:\mock\temp_root\cache\shader.bin");
        assert_eq!(t_label.as_deref(), Some(r"T:\cache\shader.bin"));
        assert!(is_mounted('g') && is_mounted('T') && !is_mounted('Q'));

        // Host paths under a mounted root are shown by console drive, never by host directory.
        assert_eq!(redact_host_path(r"D:\mock\game_root\pack\*"), r"G:\pack\*");
        assert_eq!(redact_host_path(r"\\?\d:\MOCK\temp_root"), r"T:\");
        // A sibling that merely shares the prefix text is not under the mount.
        assert_eq!(redact_host_path(r"D:\mock\game_rootish\x"), r"D:\mock\game_rootish\x");
    }

    #[test]
    fn redacts_private_words_in_unmounted_host_paths() {
        add_private_path(std::path::Path::new(r"E:\Library\SecretTitle\Content"), Some("SecretGame"));
        assert_eq!(
            redact_host_path(r"C:\Users\someone\Saved Games\SecretTitle\profiles\*"),
            r"C:\Users\someone\Saved Games\<dir>\profiles\*"
        );
        assert_eq!(redact_host_path(r"C:\x\my_secretgame_cache\a.bin"), r"C:\x\<dir>\a.bin");
        assert_eq!(redact_host_path(r"C:\Windows\System32\kernel32.dll"), r"C:\Windows\System32\kernel32.dll");
    }
}
