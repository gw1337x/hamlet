//! Clean-room offline air-gap shims for Windows networking and error-reporting DLLs.
//!
//! Ensures the guest title can never open host sockets, perform DNS lookups, send HTTP
//! requests, or upload Windows Error Reporting telemetry. Every blocked DLL is intercepted
//! both at static IAT resolution (`thunks.rs`) and dynamic loading (`dynload.rs`).

use crate::thunks::ThunkRegistry;
use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_void};
use std::net::{Ipv4Addr, Ipv6Addr};
use windows_sys::Win32::Foundation::SetLastError;

/// `ERROR_WINHTTP_CANNOT_CONNECT`
pub const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
/// `WSAENETUNREACH`
pub const WSAENETUNREACH: i32 = 10051;
/// `WSAEFAULT`
const WSAEFAULT: i32 = 10014;
/// `INVALID_SOCKET` on 64-bit Windows (`(SOCKET)(~0)`).
pub const INVALID_SOCKET: usize = usize::MAX;
/// `SOCKET_ERROR`
pub const SOCKET_ERROR: i32 = -1;
/// `INADDR_NONE`
const INADDR_NONE: u32 = u32::MAX;
/// `WINHTTP_INVALID_STATUS_CALLBACK` (`(WINHTTP_STATUS_CALLBACK)(-1)`).
const WINHTTP_INVALID_STATUS_CALLBACK: usize = usize::MAX;
/// `WSA_WAIT_FAILED`
const WSA_WAIT_FAILED: u32 = 0xFFFF_FFFF;
const AF_INET: i32 = 2;
const AF_INET6: i32 = 23;
/// `sizeof(WSADATA)` on 64-bit Windows.
const WSADATA_SIZE_X64: usize = 408;

thread_local! {
    static WSA_LAST_ERROR: Cell<i32> = const { Cell::new(WSAENETUNREACH) };
    static INET_NTOA_BUF: RefCell<[u8; 32]> = const { RefCell::new([0u8; 32]) };
}

/// DLLs that must NEVER fall through to host Windows `LoadLibrary` / `GetProcAddress`.
pub fn is_offline_blocked_dll(dll_lower: &str) -> bool {
    matches!(
        dll_lower,
        "winhttp.dll"
            | "ws2_32.dll"
            | "wsock32.dll"
            | "wininet.dll"
            | "dnsapi.dll"
            | "api-ms-win-core-windowserrorreporting-l1-1-0.dll"
            | "wer.dll"
    )
}

#[inline]
fn set_wsa_err(code: i32) {
    WSA_LAST_ERROR.with(|c| c.set(code));
    unsafe { SetLastError(code as u32) };
}

#[inline]
fn set_winhttp_offline() {
    unsafe { SetLastError(ERROR_WINHTTP_CANNOT_CONNECT) };
}

// ---------------------------------------------------------------------------
// WinHTTP offline stubs
// ---------------------------------------------------------------------------

unsafe extern "system" fn winhttp_ret_null() -> *mut c_void {
    set_winhttp_offline();
    std::ptr::null_mut()
}

unsafe extern "system" fn winhttp_ret_false() -> i32 {
    set_winhttp_offline();
    0
}

unsafe extern "system" fn winhttp_close_handle(_handle: *mut c_void) -> i32 {
    1 // TRUE
}

unsafe extern "system" fn winhttp_set_status_callback() -> usize {
    set_winhttp_offline();
    WINHTTP_INVALID_STATUS_CALLBACK
}

unsafe extern "system" fn winhttp_query_data_available(
    _req: *mut c_void,
    out_bytes: *mut u32,
) -> i32 {
    if !out_bytes.is_null() {
        unsafe { *out_bytes = 0 };
    }
    set_winhttp_offline();
    0
}

unsafe extern "system" fn winhttp_read_or_write_data(
    _req: *mut c_void,
    _buf: *mut c_void,
    _num_bytes: u32,
    out_bytes: *mut u32,
) -> i32 {
    if !out_bytes.is_null() {
        unsafe { *out_bytes = 0 };
    }
    set_winhttp_offline();
    0
}

// ---------------------------------------------------------------------------
// WinInet & DnsApi offline stubs
// ---------------------------------------------------------------------------

unsafe extern "system" fn internet_get_connected_state(flags: *mut u32, _reserved: u32) -> i32 {
    if !flags.is_null() {
        unsafe { *flags = 0 };
    }
    set_winhttp_offline();
    0
}

unsafe extern "system" fn dns_query_offline(
    _name: *const c_void,
    _wtype: u16,
    _options: u32,
    _extra: *mut c_void,
    pp_results: *mut *mut c_void,
    _reserved: *mut c_void,
) -> i32 {
    if !pp_results.is_null() {
        unsafe { *pp_results = std::ptr::null_mut() };
    }
    set_wsa_err(WSAENETUNREACH);
    WSAENETUNREACH
}

unsafe extern "system" fn dns_free_noop() {}

// ---------------------------------------------------------------------------
// Winsock2 (ws2_32.dll) offline stubs & pure local helpers
// ---------------------------------------------------------------------------

unsafe extern "system" fn wsa_startup(version_requested: u16, wsa_data: *mut u8) -> i32 {
    if !wsa_data.is_null() {
        unsafe {
            std::ptr::write_bytes(wsa_data, 0, WSADATA_SIZE_X64);
            let ver = if version_requested == 0 {
                0x0202u16
            } else {
                version_requested
            };
            std::ptr::copy_nonoverlapping(ver.to_le_bytes().as_ptr(), wsa_data, 2);
            std::ptr::copy_nonoverlapping(0x0202u16.to_le_bytes().as_ptr(), wsa_data.add(2), 2);
            let desc = b"Hamlet Offline Winsock\0";
            std::ptr::copy_nonoverlapping(desc.as_ptr(), wsa_data.add(16), desc.len());
            let status = b"Offline\0";
            std::ptr::copy_nonoverlapping(status.as_ptr(), wsa_data.add(273), status.len());
        }
    }
    0
}

unsafe extern "system" fn wsa_cleanup() -> i32 {
    0
}

unsafe extern "system" fn wsa_get_last_error() -> i32 {
    WSA_LAST_ERROR.with(|c| c.get())
}

unsafe extern "system" fn wsa_set_last_error(err: i32) {
    set_wsa_err(err);
}

unsafe extern "system" fn ws_htons(v: u16) -> u16 {
    v.to_be()
}

unsafe extern "system" fn ws_htonl(v: u32) -> u32 {
    v.to_be()
}

unsafe extern "system" fn ws_ntohs(v: u16) -> u16 {
    u16::from_be(v)
}

unsafe extern "system" fn ws_ntohl(v: u32) -> u32 {
    u32::from_be(v)
}

unsafe extern "system" fn ws_inet_addr(cp: *const u8) -> u32 {
    if cp.is_null() {
        return INADDR_NONE;
    }
    let Ok(s) = (unsafe { CStr::from_ptr(cp as *const i8) }).to_str() else {
        return INADDR_NONE;
    };
    let s = s.trim();
    if let Ok(ip) = s.parse::<Ipv4Addr>() {
        return u32::from_ne_bytes(ip.octets());
    }
    // Support legacy BSD shorthand (single integer) if ever passed.
    if let Ok(v) = s.parse::<u32>() {
        return v.to_be();
    }
    INADDR_NONE
}

unsafe extern "system" fn ws_inet_ntoa(in_addr: u32) -> *const u8 {
    let octets = in_addr.to_ne_bytes();
    let s = format!("{}.{}.{}.{}\0", octets[0], octets[1], octets[2], octets[3]);
    INET_NTOA_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        let bytes = s.as_bytes();
        let n = bytes.len().min(buf.len());
        buf[..n].copy_from_slice(&bytes[..n]);
        let last = buf.len() - 1;
        buf[last] = 0;
        buf.as_ptr()
    })
}

fn parse_inet_pton_str(family: i32, s: &str, dst: *mut u8) -> i32 {
    if dst.is_null() {
        set_wsa_err(WSAEFAULT);
        return -1;
    }
    match family {
        AF_INET => match s.parse::<Ipv4Addr>() {
            Ok(ip) => {
                unsafe { std::ptr::copy_nonoverlapping(ip.octets().as_ptr(), dst, 4) };
                1
            }
            Err(_) => 0,
        },
        AF_INET6 => match s.parse::<Ipv6Addr>() {
            Ok(ip) => {
                unsafe { std::ptr::copy_nonoverlapping(ip.octets().as_ptr(), dst, 16) };
                1
            }
            Err(_) => 0,
        },
        _ => {
            set_wsa_err(10047); // WSAEAFNOSUPPORT
            -1
        }
    }
}

unsafe extern "system" fn ws_inet_pton_a(family: i32, src: *const u8, dst: *mut u8) -> i32 {
    if src.is_null() {
        set_wsa_err(WSAEFAULT);
        return -1;
    }
    let Ok(s) = (unsafe { CStr::from_ptr(src as *const i8) }).to_str() else {
        return 0;
    };
    parse_inet_pton_str(family, s, dst)
}

unsafe extern "system" fn ws_inet_pton_w(family: i32, src: *const u16, dst: *mut u8) -> i32 {
    if src.is_null() {
        set_wsa_err(WSAEFAULT);
        return -1;
    }
    let mut len = 0usize;
    while len < 128 && unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(src, len) });
    parse_inet_pton_str(family, &s, dst)
}

fn format_inet_ntop(family: i32, src: *const u8) -> Option<String> {
    if src.is_null() {
        return None;
    }
    match family {
        AF_INET => {
            let mut b = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(src, b.as_mut_ptr(), 4) };
            Some(Ipv4Addr::from(b).to_string())
        }
        AF_INET6 => {
            let mut b = [0u8; 16];
            unsafe { std::ptr::copy_nonoverlapping(src, b.as_mut_ptr(), 16) };
            Some(Ipv6Addr::from(b).to_string())
        }
        _ => None,
    }
}

unsafe extern "system" fn ws_inet_ntop_a(
    family: i32,
    src: *const u8,
    dst: *mut u8,
    size: usize,
) -> *const u8 {
    let Some(s) = format_inet_ntop(family, src) else {
        set_wsa_err(WSAEFAULT);
        return std::ptr::null();
    };
    let bytes = s.as_bytes();
    if dst.is_null() || size <= bytes.len() {
        set_wsa_err(10022); // WSAEINVAL
        return std::ptr::null();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        *dst.add(bytes.len()) = 0;
    }
    dst
}

unsafe extern "system" fn ws_inet_ntop_w(
    family: i32,
    src: *const u8,
    dst: *mut u16,
    size: usize,
) -> *const u16 {
    let Some(s) = format_inet_ntop(family, src) else {
        set_wsa_err(WSAEFAULT);
        return std::ptr::null();
    };
    let wide: Vec<u16> = s.encode_utf16().collect();
    if dst.is_null() || size <= wide.len() {
        set_wsa_err(10022);
        return std::ptr::null();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        *dst.add(wide.len()) = 0;
    }
    dst
}

unsafe extern "system" fn ws_gethostname(name: *mut u8, namelen: i32) -> i32 {
    const LOCAL_HOST: &[u8] = b"hamlet-offline\0";
    if name.is_null() || namelen < LOCAL_HOST.len() as i32 {
        set_wsa_err(WSAEFAULT);
        return SOCKET_ERROR;
    }
    unsafe { std::ptr::copy_nonoverlapping(LOCAL_HOST.as_ptr(), name, LOCAL_HOST.len()) };
    0
}

unsafe extern "system" fn ws_fd_isset(fd: usize, set: *const u8) -> i32 {
    if set.is_null() {
        return 0;
    }
    // Win64 fd_set: u32 fd_count (4 bytes), 4 bytes padding, usize fd_array[64].
    let count = unsafe { *(set as *const u32) }.min(64) as usize;
    let arr = unsafe { set.add(8) as *const usize };
    for i in 0..count {
        if unsafe { *arr.add(i) } == fd {
            return 1;
        }
    }
    0
}

unsafe extern "system" fn ws_ret_invalid_socket() -> usize {
    set_wsa_err(WSAENETUNREACH);
    INVALID_SOCKET
}

unsafe extern "system" fn ws_ret_socket_error() -> i32 {
    set_wsa_err(WSAENETUNREACH);
    SOCKET_ERROR
}

unsafe extern "system" fn ws_ret_null() -> *mut c_void {
    set_wsa_err(WSAENETUNREACH);
    std::ptr::null_mut()
}

unsafe extern "system" fn ws_getaddrinfo(
    _node: *const c_void,
    _service: *const c_void,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    if !res.is_null() {
        unsafe { *res = std::ptr::null_mut() };
    }
    set_wsa_err(WSAENETUNREACH);
    WSAENETUNREACH
}

unsafe extern "system" fn ws_getaddrinfo_ex(
    _name: *const c_void,
    _service: *const c_void,
    _ns: u32,
    _nsp_id: *const c_void,
    _hints: *const c_void,
    res: *mut *mut c_void,
    _timeout: *mut c_void,
    _overlapped: *mut c_void,
    _completion: *mut c_void,
    _handle: *mut *mut c_void,
) -> i32 {
    if !res.is_null() {
        unsafe { *res = std::ptr::null_mut() };
    }
    set_wsa_err(WSAENETUNREACH);
    WSAENETUNREACH
}

unsafe extern "system" fn ws_freeaddrinfo_noop(_res: *mut c_void) {}

unsafe extern "system" fn ws_getnameinfo_offline() -> i32 {
    set_wsa_err(WSAENETUNREACH);
    WSAENETUNREACH
}

unsafe extern "system" fn wsa_close_event(_ev: *mut c_void) -> i32 {
    1
}

unsafe extern "system" fn wsa_wait_failed() -> u32 {
    set_wsa_err(WSAENETUNREACH);
    WSA_WAIT_FAILED
}

// ---------------------------------------------------------------------------
// Windows Error Reporting offline no-ops
// ---------------------------------------------------------------------------

unsafe extern "system" fn wer_return_ok() -> i32 {
    0 // S_OK
}

// ---------------------------------------------------------------------------
// Registry wiring
// ---------------------------------------------------------------------------

pub fn register_offline_thunks(reg: &mut ThunkRegistry) {
    // 1) winhttp.dll
    reg.register_gdkx("winhttp.dll", "WinHttpCloseHandle", winhttp_close_handle as *const () as usize);
    for sym in ["WinHttpOpen", "WinHttpConnect", "WinHttpOpenRequest"] {
        reg.register_gdkx("winhttp.dll", sym, winhttp_ret_null as *const () as usize);
    }
    reg.register_gdkx(
        "winhttp.dll",
        "WinHttpSetStatusCallback",
        winhttp_set_status_callback as *const () as usize,
    );
    reg.register_gdkx(
        "winhttp.dll",
        "WinHttpQueryDataAvailable",
        winhttp_query_data_available as *const () as usize,
    );
    reg.register_gdkx(
        "winhttp.dll",
        "WinHttpReadData",
        winhttp_read_or_write_data as *const () as usize,
    );
    reg.register_gdkx(
        "winhttp.dll",
        "WinHttpWriteData",
        winhttp_read_or_write_data as *const () as usize,
    );
    for sym in [
        "WinHttpAddRequestHeaders",
        "WinHttpCheckPlatform",
        "WinHttpCrackUrl",
        "WinHttpCreateUrl",
        "WinHttpGetDefaultProxyConfiguration",
        "WinHttpGetIEProxyConfigForCurrentUser",
        "WinHttpGetProxyForUrl",
        "WinHttpQueryHeaders",
        "WinHttpQueryOption",
        "WinHttpReceiveResponse",
        "WinHttpSendRequest",
        "WinHttpSetCredentials",
        "WinHttpSetOption",
        "WinHttpSetTimeouts",
    ] {
        reg.register_gdkx("winhttp.dll", sym, winhttp_ret_false as *const () as usize);
    }

    // 2) ws2_32.dll & wsock32.dll (by both symbol name and standard Winsock ordinal)
    for dll in ["ws2_32.dll", "wsock32.dll"] {
        let mut reg_ws = |name: &str, ord: Option<u16>, addr: usize| {
            reg.register_gdkx(dll, name, addr);
            if let Some(o) = ord {
                reg.register_gdkx(dll, &format!("#{o}"), addr);
            }
        };

        reg_ws("WSAStartup", Some(115), wsa_startup as *const () as usize);
        reg_ws("WSACleanup", Some(116), wsa_cleanup as *const () as usize);
        reg_ws("WSAGetLastError", Some(111), wsa_get_last_error as *const () as usize);
        reg_ws("WSASetLastError", Some(112), wsa_set_last_error as *const () as usize);

        // Pure local byte-order & address helpers
        reg_ws("htonl", Some(8), ws_htonl as *const () as usize);
        reg_ws("htons", Some(9), ws_htons as *const () as usize);
        reg_ws("ntohl", Some(14), ws_ntohl as *const () as usize);
        reg_ws("ntohs", Some(15), ws_ntohs as *const () as usize);
        reg_ws("inet_addr", Some(11), ws_inet_addr as *const () as usize);
        reg_ws("inet_ntoa", Some(12), ws_inet_ntoa as *const () as usize);
        reg_ws("inet_pton", None, ws_inet_pton_a as *const () as usize);
        reg_ws("InetPtonA", None, ws_inet_pton_a as *const () as usize);
        reg_ws("InetPtonW", None, ws_inet_pton_w as *const () as usize);
        reg_ws("inet_ntop", None, ws_inet_ntop_a as *const () as usize);
        reg_ws("InetNtopA", None, ws_inet_ntop_a as *const () as usize);
        reg_ws("InetNtopW", None, ws_inet_ntop_w as *const () as usize);
        reg_ws("gethostname", Some(57), ws_gethostname as *const () as usize);
        reg_ws("__WSAFDIsSet", Some(151), ws_fd_isset as *const () as usize);

        // Socket creation / accept -> INVALID_SOCKET
        reg_ws("accept", Some(1), ws_ret_invalid_socket as *const () as usize);
        reg_ws("socket", Some(23), ws_ret_invalid_socket as *const () as usize);
        reg_ws("WSASocketA", None, ws_ret_invalid_socket as *const () as usize);
        reg_ws("WSASocketW", None, ws_ret_invalid_socket as *const () as usize);
        reg_ws("WSAAccept", None, ws_ret_invalid_socket as *const () as usize);

        // Socket / IO operations -> SOCKET_ERROR (-1)
        for (name, ord) in [
            ("bind", Some(2)),
            ("closesocket", Some(3)),
            ("connect", Some(4)),
            ("getpeername", Some(5)),
            ("getsockname", Some(6)),
            ("getsockopt", Some(7)),
            ("ioctlsocket", Some(10)),
            ("listen", Some(13)),
            ("recv", Some(16)),
            ("recvfrom", Some(17)),
            ("select", Some(18)),
            ("send", Some(19)),
            ("sendto", Some(20)),
            ("setsockopt", Some(21)),
            ("shutdown", Some(22)),
            ("WSAConnect", None),
            ("WSASend", None),
            ("WSASendTo", None),
            ("WSARecv", None),
            ("WSARecvFrom", None),
            ("WSAIoctl", None),
            ("WSAPoll", None),
            ("WSAEventSelect", None),
            ("WSAEnumNetworkEvents", None),
        ] {
            reg_ws(name, ord, ws_ret_socket_error as *const () as usize);
        }

        // WSA event helpers
        reg_ws("WSACreateEvent", None, ws_ret_null as *const () as usize);
        reg_ws("WSACloseEvent", None, wsa_close_event as *const () as usize);
        reg_ws("WSAWaitForMultipleEvents", None, wsa_wait_failed as *const () as usize);

        // DNS & host lookup -> offline failure
        reg_ws("getaddrinfo", None, ws_getaddrinfo as *const () as usize);
        reg_ws("GetAddrInfoW", None, ws_getaddrinfo as *const () as usize);
        reg_ws("GetAddrInfoExA", None, ws_getaddrinfo_ex as *const () as usize);
        reg_ws("GetAddrInfoExW", None, ws_getaddrinfo_ex as *const () as usize);
        reg_ws("freeaddrinfo", None, ws_freeaddrinfo_noop as *const () as usize);
        reg_ws("FreeAddrInfoW", None, ws_freeaddrinfo_noop as *const () as usize);
        reg_ws("FreeAddrInfoEx", Some(24), ws_freeaddrinfo_noop as *const () as usize);
        reg_ws("FreeAddrInfoExW", None, ws_freeaddrinfo_noop as *const () as usize);
        reg_ws("getnameinfo", None, ws_getnameinfo_offline as *const () as usize);
        reg_ws("GetNameInfoW", None, ws_getnameinfo_offline as *const () as usize);
        for (name, ord) in [
            ("gethostbyaddr", Some(51)),
            ("gethostbyname", Some(52)),
            ("getprotobyname", Some(53)),
            ("getprotobynumber", Some(54)),
            ("getservbyname", Some(55)),
            ("getservbyport", Some(56)),
        ] {
            reg_ws(name, ord, ws_ret_null as *const () as usize);
        }
    }

    // 3) Windows Error Reporting (clean offline no-op, S_OK)
    for dll in ["api-ms-win-core-windowserrorreporting-l1-1-0.dll", "wer.dll"] {
        for sym in [
            "WerRegisterFile",
            "WerUnregisterFile",
            "WerRegisterMemoryBlock",
            "WerUnregisterMemoryBlock",
            "WerRegisterRuntimeExceptionModule",
            "WerUnregisterRuntimeExceptionModule",
            "WerSetFlags",
            "WerGetFlags",
            "WerRegisterCustomMetadata",
            "WerUnregisterCustomMetadata",
            "WerRegisterAppLocalDump",
            "WerUnregisterAppLocalDump",
            "WerReportCreate",
            "WerReportSubmit",
            "WerReportCloseHandle",
            "WerReportAddFile",
            "WerReportAddDump",
            "WerReportSetParameter",
        ] {
            reg.register_gdkx(dll, sym, wer_return_ok as *const () as usize);
        }
    }

    // 4) wininet.dll (offline stubs)
    reg.register_gdkx("wininet.dll", "InternetCloseHandle", winhttp_close_handle as *const () as usize);
    reg.register_gdkx(
        "wininet.dll",
        "InternetGetConnectedState",
        internet_get_connected_state as *const () as usize,
    );
    for sym in [
        "InternetOpenA",
        "InternetOpenW",
        "InternetOpenUrlA",
        "InternetOpenUrlW",
        "InternetConnectA",
        "InternetConnectW",
        "HttpOpenRequestA",
        "HttpOpenRequestW",
    ] {
        reg.register_gdkx("wininet.dll", sym, winhttp_ret_null as *const () as usize);
    }
    for sym in [
        "HttpSendRequestA",
        "HttpSendRequestW",
        "HttpQueryInfoA",
        "HttpQueryInfoW",
        "InternetReadFile",
        "InternetWriteFile",
        "InternetSetOptionA",
        "InternetSetOptionW",
        "InternetCrackUrlA",
        "InternetCrackUrlW",
    ] {
        reg.register_gdkx("wininet.dll", sym, winhttp_ret_false as *const () as usize);
    }

    // 5) dnsapi.dll (offline stubs)
    for sym in ["DnsQuery_A", "DnsQuery_W", "DnsQuery_UTF8", "DnsQueryEx"] {
        reg.register_gdkx("dnsapi.dll", sym, dns_query_offline as *const () as usize);
    }
    for sym in ["DnsRecordListFree", "DnsFree"] {
        reg.register_gdkx("dnsapi.dll", sym, dns_free_noop as *const () as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thunks::{ResolutionKind, ThunkRegistry};
    use hamlet_pe::ImportSymbol;

    fn sym_name(name: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        }
    }

    #[test]
    fn blocked_network_and_wer_dlls_never_passthrough() {
        let reg = ThunkRegistry::new();

        // All 15 title winhttp imports
        for name in [
            "WinHttpAddRequestHeaders",
            "WinHttpCloseHandle",
            "WinHttpConnect",
            "WinHttpCrackUrl",
            "WinHttpOpen",
            "WinHttpOpenRequest",
            "WinHttpQueryDataAvailable",
            "WinHttpQueryHeaders",
            "WinHttpReadData",
            "WinHttpReceiveResponse",
            "WinHttpSendRequest",
            "WinHttpSetOption",
            "WinHttpSetStatusCallback",
            "WinHttpSetTimeouts",
            "WinHttpWriteData",
        ] {
            let (kind, addr) = reg.resolve("winhttp.dll", &sym_name(name));
            assert_eq!(kind, ResolutionKind::HamletGdkx, "winhttp!{name}");
            assert!(addr.is_some());
        }

        // All 25 title ws2_32 imports (23 ordinals + 2 names)
        for ord in [
            1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 52, 57, 111, 115, 151,
        ] {
            let (kind, addr) = reg.resolve("ws2_32.dll", &ImportSymbol::Ordinal(ord));
            assert_eq!(kind, ResolutionKind::HamletGdkx, "ws2_32!#{ord}");
            assert!(addr.is_some());
        }
        for name in ["getaddrinfo", "freeaddrinfo", "WSAStartup", "WSACleanup", "socket", "connect"] {
            let (kind, addr) = reg.resolve("ws2_32.dll", &sym_name(name));
            assert_eq!(kind, ResolutionKind::HamletGdkx, "ws2_32!{name}");
            assert!(addr.is_some());
        }

        // WER import
        let (kind, addr) = reg.resolve(
            "api-ms-win-core-windowserrorreporting-l1-1-0.dll",
            &sym_name("WerRegisterFile"),
        );
        assert_eq!(kind, ResolutionKind::HamletGdkx);
        assert!(addr.is_some());

        // Unknown symbols on blocked DLLs must NEVER fall through to HostPassThrough!
        for dll in [
            "winhttp.dll",
            "ws2_32.dll",
            "wininet.dll",
            "dnsapi.dll",
            "api-ms-win-core-windowserrorreporting-l1-1-0.dll",
            "wer.dll",
        ] {
            let (kind, addr) = reg.resolve(dll, &sym_name("SomeUnknownNetworkExport"));
            assert_eq!(kind, ResolutionKind::Unresolved, "{dll} leaked to host!");
            assert!(addr.is_none());
        }
    }

    #[test]
    fn offline_ws2_and_winhttp_behavior_is_local() {
        let mut wsadata = [0xAAu8; WSADATA_SIZE_X64];
        assert_eq!(unsafe { wsa_startup(0x0202, wsadata.as_mut_ptr()) }, 0);
        assert_eq!(u16::from_le_bytes([wsadata[0], wsadata[1]]), 0x0202);
        assert_eq!(u16::from_le_bytes([wsadata[2], wsadata[3]]), 0x0202);

        // Pure byte-order and IPv4 parsing
        assert_eq!(unsafe { ws_htons(0x1234) }, 0x3412);
        assert_eq!(unsafe { ws_ntohs(0x3412) }, 0x1234);
        assert_eq!(unsafe { ws_htonl(0x1234_5678) }, 0x7856_3412);
        assert_eq!(unsafe { ws_ntohl(0x7856_3412) }, 0x1234_5678);
        let addr = unsafe { ws_inet_addr(b"127.0.0.1\0".as_ptr()) };
        assert_eq!(addr.to_ne_bytes(), [127, 0, 0, 1]);
        let ntoa = unsafe { CStr::from_ptr(ws_inet_ntoa(addr) as *const i8) };
        assert_eq!(ntoa.to_str().unwrap(), "127.0.0.1");

        // Offline socket / DNS / WinHTTP failures
        assert_eq!(unsafe { ws_ret_invalid_socket() }, INVALID_SOCKET);
        assert_eq!(unsafe { wsa_get_last_error() }, WSAENETUNREACH);
        assert_eq!(unsafe { ws_ret_socket_error() }, SOCKET_ERROR);
        assert_eq!(unsafe { wsa_get_last_error() }, WSAENETUNREACH);

        let mut res = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe {
                ws_getaddrinfo(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut res,
                )
            },
            WSAENETUNREACH
        );
        assert!(res.is_null());

        assert!(unsafe { winhttp_ret_null() }.is_null());
        assert_eq!(unsafe { winhttp_ret_false() }, 0);
        assert_eq!(unsafe { winhttp_close_handle(std::ptr::null_mut()) }, 1);
        assert_eq!(unsafe { wer_return_ok() }, 0);
        assert_eq!(unsafe { wsa_cleanup() }, 0);
    }

    #[test]
    fn dynload_virtualizes_blocked_network_and_wer_dlls() {
        for dll in [
            "winhttp.dll",
            "ws2_32.dll",
            "wininet.dll",
            "dnsapi.dll",
            "api-ms-win-core-windowserrorreporting-l1-1-0.dll",
            "wer.dll",
        ] {
            assert!(
                crate::dynload::is_virtual_dll_for_test(dll),
                "{dll} not virtualized in dynload"
            );
        }
    }
}
