use crate::boot;
use crate::thunks::ThunkRegistry;
use hamlet_pe::ImportSymbol;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameA, GetModuleFileNameW, GetModuleHandleA, GetModuleHandleW, GetProcAddress,
    LoadLibraryA, LoadLibraryExA, LoadLibraryExW, LoadLibraryW,
};

const SYNTH_HMOD_BASE: usize = 0x7F00_0000;

struct DynLoadState {
    guest_image_base: AtomicUsize,
    guest_exe_path_a: Mutex<Vec<u8>>,
    guest_exe_path_w: Mutex<Vec<u16>>,
    guest_cmdline_a: Mutex<Vec<u8>>,
    synth_to_dll: Mutex<HashMap<usize, String>>,
    dll_to_synth: Mutex<HashMap<String, usize>>,
    next_synth: AtomicUsize,
}

static DYN_STATE: OnceLock<DynLoadState> = OnceLock::new();
static GLOBAL_REGISTRY: OnceLock<ThunkRegistry> = OnceLock::new();

fn state() -> &'static DynLoadState {
    DYN_STATE.get_or_init(|| DynLoadState {
        guest_image_base: AtomicUsize::new(0),
        guest_exe_path_a: Mutex::new(Vec::new()),
        guest_exe_path_w: Mutex::new(Vec::new()),
        guest_cmdline_a: Mutex::new(Vec::new()),
        synth_to_dll: Mutex::new(HashMap::new()),
        dll_to_synth: Mutex::new(HashMap::new()),
        next_synth: AtomicUsize::new(SYNTH_HMOD_BASE + 0x1000),
    })
}

pub fn set_guest_image_base(base: usize) {
    state().guest_image_base.store(base, Ordering::SeqCst);
}

/// Configure the virtual console executable path (e.g. `G:\<exe_filename>`) returned by
/// `GetModuleFileNameA/W(NULL | guest_base)` and `GetCommandLineA()`.
pub fn set_guest_exe_virtual_path(virt_path: &str) {
    let st = state();
    let mut a = virt_path.as_bytes().to_vec();
    a.push(0);
    *st.guest_exe_path_a.lock().unwrap() = a;

    let mut w: Vec<u16> = virt_path.encode_utf16().collect();
    w.push(0);
    *st.guest_exe_path_w.lock().unwrap() = w;

    let mut cmd = format!("\"{virt_path}\"").into_bytes();
    cmd.push(0);
    *st.guest_cmdline_a.lock().unwrap() = cmd;
}

/// Describe an address for logs: `image+0x<rva>` when it lies inside the mapped title image
/// (assumed below 4 GiB in size), else the raw value.
pub fn describe_guest_address(addr: usize) -> String {
    let base = state().guest_image_base.load(Ordering::Relaxed);
    if base != 0 && addr >= base && addr - base < 0x1_0000_0000 {
        format!("image+0x{:x}", addr - base)
    } else {
        format!("0x{addr:x}")
    }
}

pub fn set_global_registry(reg: ThunkRegistry) {
    let _ = GLOBAL_REGISTRY.set(reg);
}

fn synth_handle_for(dll_lower: &str) -> HMODULE {
    let st = state();
    let mut d2s = st.dll_to_synth.lock().unwrap();
    if let Some(&h) = d2s.get(dll_lower) {
        return h as HMODULE;
    }
    let h = st.next_synth.fetch_add(0x1000, Ordering::Relaxed);
    d2s.insert(dll_lower.to_string(), h);
    st.synth_to_dll
        .lock()
        .unwrap()
        .insert(h, dll_lower.to_string());
    h as HMODULE
}

fn read_wide_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while len < 512 {
        let ch = unsafe { *ptr.add(len) };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(slice)
}

fn normalize_dll_name(raw: &str) -> String {
    let base = raw
        .rsplit(|c| c == '\\' || c == '/')
        .next()
        .unwrap_or(raw)
        .to_ascii_lowercase();
    if base.ends_with(".dll") {
        base
    } else {
        format!("{base}.dll")
    }
}

fn is_virtual_console_dll(dll_lower: &str) -> bool {
    crate::net_offline::is_offline_blocked_dll(dll_lower)
        || matches!(
            dll_lower,
            "d3d12_xs.dll"
                | "d3d12_x.dll"
                | "xg_xs.dll"
                | "xg_x.dll"
                | "xmem.dll"
                | "xboxbvhbuilder.dll"
                | "amd_fidelityfx_loader_xbox.dll"
                | "xcrdapi.dll"
                | "acphal.dll"
                | "chad.dll"
                | "xapu.dll"
                | "bink2scarlett.dll"
                | "libhttpclient.gdk.dll"
                | "xgameplatform.dll"
                | "xgameruntime.dll"
                | "xcrypt.dll"
                | "pixevt.dll"
                | "etwplus.dll"
                | "gameinput.dll"
        )
}

#[cfg(test)]
pub(crate) fn is_virtual_dll_for_test(dll_lower: &str) -> bool {
    is_virtual_console_dll(dll_lower)
}

pub unsafe extern "system" fn hook_register_class_ex_a(wc: *const u8) -> u16 {
    type FnReg = unsafe extern "system" fn(*const u8) -> u16;
    static REAL: OnceLock<Option<FnReg>> = OnceLock::new();
    let Some(real) = *REAL.get_or_init(|| unsafe {
        let h = LoadLibraryA(b"user32.dll\0".as_ptr());
        GetProcAddress(h, b"RegisterClassExA\0".as_ptr())
            .map(|p| std::mem::transmute::<_, FnReg>(p))
    }) else {
        return 0;
    };
    if wc.is_null() {
        return 0;
    }
    let mut copy = [0u8; 80];
    unsafe { std::ptr::copy_nonoverlapping(wc, copy.as_mut_ptr(), 80) };
    let guest = state().guest_image_base.load(Ordering::Relaxed);
    let hinst = usize::from_le_bytes(copy[0x18..0x20].try_into().unwrap());
    if hinst == 0 || hinst == guest {
        let host = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
        copy[0x18..0x20].copy_from_slice(&host.to_le_bytes());
    }
    let atom = unsafe { real(copy.as_ptr()) };
    boot::record_dynamic_load(format!("RegisterClassExA -> atom=0x{atom:x}"));
    atom
}

#[repr(C)]
#[derive(Default)]
struct WinRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn ShowWindow(hwnd: *mut c_void, cmd: i32) -> i32;
    fn UpdateWindow(hwnd: *mut c_void) -> i32;
    fn SystemParametersInfoW(action: u32, uparam: u32, pvparam: *mut c_void, winini: u32) -> i32;
}

const WS_CHILD: u32 = 0x4000_0000;
const CW_USEDEFAULT: i32 = i32::MIN;
const SPI_GETWORKAREA: u32 = 0x0030;
const SW_SHOWNORMAL: i32 = 1;
const SW_SHOW: i32 = 5;
const SW_SHOWDEFAULT: i32 = 10;

pub unsafe extern "system" fn hook_show_window(hwnd: *mut c_void, cmd: i32) -> i32 {
    let eff = if cmd == SW_SHOWDEFAULT { SW_SHOWNORMAL } else { cmd };
    unsafe { ShowWindow(hwnd, eff) }
}
/// Largest window the fit logic leaves alone (and the cap it scales down to).
const FIT_MAX: (i32, i32) = (1920, 1080);

/// Fit a top-level window request onto the desktop: anything larger than 1920x1080 or the
/// primary work area is scaled down (aspect preserved) and centred. Disable with
/// `HAMLET_WINDOW_FIT=0`.
fn fit_window(x: i32, y: i32, w: i32, h: i32) -> (i32, i32, i32, i32) {
    if std::env::var("HAMLET_WINDOW_FIT").is_ok_and(|v| v == "0") || w == CW_USEDEFAULT || w <= 0 || h <= 0 {
        return (x, y, w, h);
    }
    let mut work = WinRect::default();
    let have_work =
        unsafe { SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut WinRect as *mut c_void, 0) } != 0;
    let (ww, wh) = if have_work { (work.right - work.left, work.bottom - work.top) } else { FIT_MAX };
    let max_w = FIT_MAX.0.min(ww).max(320);
    let max_h = FIT_MAX.1.min(wh).max(180);
    if w <= max_w && h <= max_h {
        return (x, y, w, h);
    }
    let scale = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
    let (nw, nh) = ((w as f64 * scale) as i32, (h as f64 * scale) as i32);
    let nx = work.left + (ww - nw).max(0) / 2;
    let ny = work.top + (wh - nh).max(0) / 2;
    (nx, ny, nw, nh)
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn hook_create_window_ex_a(
    ex_style: u32,
    class_name: *const u8,
    window_name: *const u8,
    style: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    parent: *mut c_void,
    menu: *mut c_void,
    hinst: HMODULE,
    param: *mut c_void,
) -> *mut c_void {
    type FnCreate = unsafe extern "system" fn(
        u32, *const u8, *const u8, u32, i32, i32, i32, i32,
        *mut c_void, *mut c_void, HMODULE, *mut c_void,
    ) -> *mut c_void;
    static REAL: OnceLock<Option<FnCreate>> = OnceLock::new();
    let Some(real) = *REAL.get_or_init(|| unsafe {
        let m = LoadLibraryA(b"user32.dll\0".as_ptr());
        GetProcAddress(m, b"CreateWindowExA\0".as_ptr())
            .map(|p| std::mem::transmute::<_, FnCreate>(p))
    }) else {
        return std::ptr::null_mut();
    };
    let guest = state().guest_image_base.load(Ordering::Relaxed);
    let real_hinst = if hinst.is_null() || hinst as usize == guest {
        unsafe { GetModuleHandleW(std::ptr::null()) }
    } else {
        hinst
    };
    let top_level = parent.is_null() && style & WS_CHILD == 0;
    let (fx, fy, fw, fh) = if top_level { fit_window(x, y, w, h) } else { (x, y, w, h) };
    let hwnd = unsafe {
        real(
            ex_style,
            class_name,
            b"Hamlet\0".as_ptr(),
            style,
            fx,
            fy,
            fw,
            fh,
            parent,
            menu,
            real_hinst,
            param,
        )
    };
    boot::record_dynamic_load(format!(
        "CreateWindowExA({w}x{h} -> {fw}x{fh}, style=0x{style:08x}) -> hwnd=0x{:x}",
        hwnd as usize
    ));
    let _ = window_name;
    if top_level && !hwnd.is_null() {
        // Always show explicitly: when launched from a shell whose STARTUPINFO uses SW_HIDE,
        // Windows hides the first top-level window even if WS_VISIBLE was set.
        unsafe {
            ShowWindow(hwnd, SW_SHOW);
            UpdateWindow(hwnd);
        }
        hamlet_d3d12x::exports::set_presentation_window(real_hinst as *mut c_void, hwnd);
    }
    hwnd
}

pub unsafe extern "system" fn hook_get_module_file_name_a(
    hmod: HMODULE,
    buf: *mut u8,
    size: u32,
) -> u32 {
    let guest = state().guest_image_base.load(Ordering::Relaxed);
    if (hmod.is_null() || hmod as usize == guest) && !buf.is_null() && size > 0 {
        let p = state().guest_exe_path_a.lock().unwrap();
        if !p.is_empty() {
            let n = (p.len() - 1).min((size as usize).saturating_sub(1));
            unsafe {
                std::ptr::copy_nonoverlapping(p.as_ptr(), buf, n);
                *buf.add(n) = 0;
            }
            return n as u32;
        }
    }
    unsafe { GetModuleFileNameA(hmod, buf, size) }
}

pub unsafe extern "system" fn hook_get_module_file_name_w(
    hmod: HMODULE,
    buf: *mut u16,
    size: u32,
) -> u32 {
    let guest = state().guest_image_base.load(Ordering::Relaxed);
    if (hmod.is_null() || hmod as usize == guest) && !buf.is_null() && size > 0 {
        let p = state().guest_exe_path_w.lock().unwrap();
        if !p.is_empty() {
            let n = (p.len() - 1).min((size as usize).saturating_sub(1));
            unsafe {
                std::ptr::copy_nonoverlapping(p.as_ptr(), buf, n);
                *buf.add(n) = 0;
            }
            return n as u32;
        }
    }
    unsafe { GetModuleFileNameW(hmod, buf, size) }
}

pub unsafe extern "system" fn hook_get_command_line_a() -> *const u8 {
    static CMD_PTR: OnceLock<usize> = OnceLock::new();
    let ptr = *CMD_PTR.get_or_init(|| {
        let v = state().guest_cmdline_a.lock().unwrap().clone();
        if v.is_empty() {
            b"\"G:\\title.exe\"\0".as_ptr() as usize
        } else {
            Box::leak(v.into_boxed_slice()).as_ptr() as usize
        }
    });
    ptr as *const u8
}

pub unsafe extern "system" fn hook_get_module_handle_a(name: *const u8) -> HMODULE {
    if name.is_null() {
        let b = state().guest_image_base.load(Ordering::Relaxed);
        if b != 0 {
            return b as HMODULE;
        }
        return unsafe { GetModuleHandleA(std::ptr::null()) };
    }
    let s = unsafe { CStr::from_ptr(name as *const i8) }
        .to_string_lossy()
        .into_owned();
    let dll = normalize_dll_name(&s);
    if is_virtual_console_dll(&dll) {
        boot::record_dynamic_load(format!("GetModuleHandleA({s}) -> synthetic"));
        return synth_handle_for(&dll);
    }
    unsafe { GetModuleHandleA(name) }
}

pub unsafe extern "system" fn hook_get_module_handle_w(name: *const u16) -> HMODULE {
    if name.is_null() {
        let b = state().guest_image_base.load(Ordering::Relaxed);
        if b != 0 {
            return b as HMODULE;
        }
        return unsafe { GetModuleHandleW(std::ptr::null()) };
    }
    let s = read_wide_string(name);
    let dll = normalize_dll_name(&s);
    if is_virtual_console_dll(&dll) {
        boot::record_dynamic_load(format!("GetModuleHandleW({s}) -> synthetic"));
        return synth_handle_for(&dll);
    }
    unsafe { GetModuleHandleW(name) }
}

pub unsafe extern "system" fn hook_load_library_a(name: *const u8) -> HMODULE {
    if name.is_null() {
        return std::ptr::null_mut();
    }
    let s = unsafe { CStr::from_ptr(name as *const i8) }
        .to_string_lossy()
        .into_owned();
    let dll = normalize_dll_name(&s);
    boot::record_dynamic_load(format!("LoadLibraryA({s})"));
    if is_virtual_console_dll(&dll) {
        return synth_handle_for(&dll);
    }
    unsafe { LoadLibraryA(name) }
}

pub unsafe extern "system" fn hook_load_library_w(name: *const u16) -> HMODULE {
    if name.is_null() {
        return std::ptr::null_mut();
    }
    let s = read_wide_string(name);
    let dll = normalize_dll_name(&s);
    boot::record_dynamic_load(format!("LoadLibraryW({s})"));
    if is_virtual_console_dll(&dll) {
        return synth_handle_for(&dll);
    }
    unsafe { LoadLibraryW(name) }
}

pub unsafe extern "system" fn hook_load_library_ex_a(
    name: *const u8,
    file: *mut c_void,
    flags: u32,
) -> HMODULE {
    if name.is_null() {
        return std::ptr::null_mut();
    }
    let s = unsafe { CStr::from_ptr(name as *const i8) }
        .to_string_lossy()
        .into_owned();
    let dll = normalize_dll_name(&s);
    boot::record_dynamic_load(format!("LoadLibraryExA({s})"));
    if is_virtual_console_dll(&dll) {
        return synth_handle_for(&dll);
    }
    unsafe { LoadLibraryExA(name, file, flags) }
}

pub unsafe extern "system" fn hook_load_library_ex_w(
    name: *const u16,
    file: *mut c_void,
    flags: u32,
) -> HMODULE {
    if name.is_null() {
        return std::ptr::null_mut();
    }
    let s = read_wide_string(name);
    let dll = normalize_dll_name(&s);
    boot::record_dynamic_load(format!("LoadLibraryExW({s})"));
    if is_virtual_console_dll(&dll) {
        return synth_handle_for(&dll);
    }
    unsafe { LoadLibraryExW(name, file, flags) }
}

pub unsafe extern "system" fn hook_get_proc_address(
    hmod: HMODULE,
    proc_name: *const u8,
) -> *mut c_void {
    let raw_hmod = hmod as usize;
    let synth_dll = state().synth_to_dll.lock().unwrap().get(&raw_hmod).cloned();
    if let Some(dll) = synth_dll {
        let sym = if (proc_name as usize) < 0x10000 {
            ImportSymbol::Ordinal(proc_name as u16)
        } else {
            let s = unsafe { CStr::from_ptr(proc_name as *const i8) }
                .to_string_lossy()
                .into_owned();
            ImportSymbol::Name { hint: 0, name: s }
        };
        boot::record_dynamic_load(format!("GetProcAddress({dll}, {sym:?})"));
        if let Some(reg) = GLOBAL_REGISTRY.get() {
            let (_, addr) = reg.resolve(&dll, &sym);
            if let Some(a) = addr {
                return a as *mut c_void;
            }
        }
        return std::ptr::null_mut();
    }
    match unsafe { GetProcAddress(hmod, proc_name) } {
        Some(f) => f as *mut c_void,
        None => {
            if (proc_name as usize) >= 0x10000 {
                let s = unsafe { CStr::from_ptr(proc_name as *const i8) }.to_string_lossy();
                if let Ok(c) = CString::new(s.as_ref()) {
                    boot::record_dynamic_load(format!(
                        "GetProcAddress(0x{raw_hmod:x}, {}) -> NULL",
                        c.to_string_lossy()
                    ));
                }
            }
            std::ptr::null_mut()
        }
    }
}
