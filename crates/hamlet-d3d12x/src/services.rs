//! Non-D3D12 runtime services the title imports next to the graphics device:
//! the XG texture address computer, DirectStorage (factory / queue / file / status array),
//! GameInput, and the host-side BVH prebuild-size estimator.
//!
//! ## Layout status
//! Slot orders follow the public *desktop* headers of each API (`dstorage.h`,
//! `GameInput.h`). The console variants (`IDStorageFactoryX`, `IDStorageQueueX`, ...) are
//! NOT verified to share those orders. Every implemented slot therefore only writes through
//! pointer arguments that pass [`proxy::plausible_ptr`], and every other slot records
//! `"<Interface>::slot_<N>"` so a divergence shows up in the telemetry report.
//!
//! Exception: the console DirectStorage queue (slots 3-12), file (3 `Close`, 4 `GetHandle`)
//! and status-array (3-4) slots, plus the 72-byte request record ([`DsRequestRaw`]), were
//! checked against the console SDK's own interface declarations.

use crate::com::*;
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, iface, obj, rec, rt};
use crate::sys;
use crate::D3D12XRuntime;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

static DS_MOUNTS: OnceLock<Mutex<Vec<(char, PathBuf)>>> = OnceLock::new();

/// Mount a console drive letter (e.g. `'G'`, `'T'`) for `IDStorageFactoryX::OpenFile` path remapping.
pub fn set_drive_root(letter: char, root: PathBuf) {
    let upper = letter.to_ascii_uppercase();
    let mut g = DS_MOUNTS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
    g.retain(|(l, _)| *l != upper);
    g.push((upper, root));
}

fn remap_dstorage_path(raw: &str) -> PathBuf {
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(raw);
    let mut chars = stripped.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
        let rest = chars.as_str();
        if rest.is_empty() || rest.starts_with('\\') || rest.starts_with('/') {
            let upper = drive.to_ascii_uppercase();
            if let Some(mounts) = DS_MOUNTS.get() {
                if let Some((_, root)) = mounts.lock().unwrap().iter().find(|(l, _)| *l == upper) {
                    let rel = rest.trim_start_matches(['\\', '/']).replace('/', "\\");
                    return if rel.is_empty() { root.clone() } else { root.join(rel) };
                }
            }
        }
    }
    PathBuf::from(raw)
}

/// A Win32 event handle owned by a proxy (closed on drop).
pub struct OwnedEvent(pub usize);

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        sys::close_handle(self.0 as *mut c_void);
    }
}

/// Work queued on a DirectStorage queue until `Submit`. Each entry holds one reference on
/// the object it names (a file-sourced request holds one on its `IDStorageFileX`).
pub enum DsPending {
    Request(DsRequest),
    Status { array: usize, index: u32 },
    Signal { fence: usize, value: u64 },
    SetEvent { handle: usize },
}

/// Console `DSTORAGE_REQUEST` as the title passes it (x64, 72 bytes, 8-byte aligned).
///
/// | off | field |
/// |-----|-------|
/// | 0   | options bitfield ([`DsRequestOptions`]) |
/// | 8   | destination pointer (or page array + `u16` page offset at 16) |
/// | 24  | destination size `u32` (+4 pad) |
/// | 32  | file pointer + file offset `u64` at 40, or source pointer (or page array + `u16`) |
/// | 48  | source size `u32` |
/// | 52  | intermediate (BCPack) size `u32` |
/// | 56  | cancellation tag `u64` |
/// | 64  | optional request name (`const char*`) |
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DsRequestRaw {
    pub options: u64,
    pub destination: u64,
    pub destination_page_offset: u64,
    pub destination_size: u32,
    pub _pad: u32,
    pub source: u64,
    pub file_offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub cancellation_tag: u64,
    pub name: u64,
}

/// Decoded `DSTORAGE_REQUEST_OPTIONS` (one `u64`, LSB first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsRequestOptions {
    /// Bit 0.
    pub zlib: bool,
    /// Bits 1-4 (0 = none).
    pub bcpack_mode: u8,
    /// Bits 5-20 (0 = none).
    pub swizzle_mode: u16,
    /// Bit 21.
    pub destination_is_physical_pages: bool,
    /// Bit 22: 0 = file, 1 = memory.
    pub source_is_memory: bool,
    /// Bit 23.
    pub source_is_physical_pages: bool,
}

impl DsRequestOptions {
    pub fn decode(v: u64) -> Self {
        Self {
            zlib: v & 1 != 0,
            bcpack_mode: ((v >> 1) & 0xF) as u8,
            swizzle_mode: ((v >> 5) & 0xFFFF) as u16,
            destination_is_physical_pages: (v >> 21) & 1 != 0,
            source_is_memory: (v >> 22) & 1 != 0,
            source_is_physical_pages: (v >> 23) & 1 != 0,
        }
    }
}

/// Upper bound on one request's destination (the console allows up to 1 GiB with large pages).
pub const DS_MAX_REQUEST_BYTES: u32 = 1 << 30;

/// Bytes in one console physical page (`XMemAllocatePhysicalPages` hands out 64 KiB pages).
pub const PHYSICAL_PAGE_BYTES: usize = 64 * 1024;

/// Host access to console physical pages, supplied by the memory layer (`hamlet-hle`'s `xmem`)
/// at boot. Every call stays inside one page (`offset + len <= PHYSICAL_PAGE_BYTES`). Both
/// return `false` for a page handle the memory layer does not know.
#[derive(Clone, Copy)]
pub struct PhysicalPageAccessor {
    /// Copy `data` into the page at `offset`, visible through every mapping of that page.
    pub write: fn(page: u64, offset: usize, data: &[u8]) -> bool,
    /// Copy the page's bytes at `offset` into `out`.
    pub read: fn(page: u64, offset: usize, out: &mut [u8]) -> bool,
}

static PHYSICAL_PAGES: RwLock<Option<PhysicalPageAccessor>> = RwLock::new(None);

/// Optional reverse lookup mapping a console physical page handle back to its backing host/pool
/// VA so `DsDestination::Pages` writes can dirty-mark any sampled textures mapped to that page.
pub type PhysicalPageVaLookup = fn(page: u64) -> Option<u64>;

static PHYSICAL_PAGE_VA: RwLock<Option<PhysicalPageVaLookup>> = RwLock::new(None);

/// Register (or clear) the physical-page -> pool-VA reverse lookup used by `DsDestination::Pages`.
pub fn set_physical_page_va_lookup(lookup: Option<PhysicalPageVaLookup>) {
    *PHYSICAL_PAGE_VA.write().unwrap_or_else(|p| p.into_inner()) = lookup;
}

fn physical_page_va_lookup() -> Option<PhysicalPageVaLookup> {
    *PHYSICAL_PAGE_VA.read().unwrap_or_else(|p| p.into_inner())
}

/// Register (or clear) the physical-page accessor used by requests with
/// `DestinationIsPhysicalPages` / `SourceIsPhysicalPages`. Without one those requests fail
/// with `E_NOTIMPL`.
pub fn set_physical_page_accessor(accessor: Option<PhysicalPageAccessor>) {
    *PHYSICAL_PAGES.write().unwrap_or_else(|p| p.into_inner()) = accessor;
}

fn physical_page_accessor() -> Option<PhysicalPageAccessor> {
    *PHYSICAL_PAGES.read().unwrap_or_else(|p| p.into_inner())
}

/// Diagnostic sink for DirectStorage events (opened files, failed / short / placeholder
/// requests). `host_path` is the host file behind the request, if any; the sink owns redaction.
pub type DsEventSink = fn(message: &str, host_path: Option<&str>);

static DS_EVENT_SINK: RwLock<Option<DsEventSink>> = RwLock::new(None);

/// Register (or clear) the DirectStorage event sink (`hamlet-hle` forwards to `hle_events`).
pub fn set_event_sink(sink: Option<DsEventSink>) {
    *DS_EVENT_SINK.write().unwrap_or_else(|p| p.into_inner()) = sink;
}

/// Emit one event through the sink, at most `limit` times per call site.
fn ds_event(site: &AtomicUsize, limit: usize, make: impl FnOnce() -> (String, Option<String>)) {
    let Some(sink) = *DS_EVENT_SINK.read().unwrap_or_else(|p| p.into_inner()) else { return };
    let n = site.fetch_add(1, Ordering::Relaxed);
    if n < limit {
        let (msg, path) = make();
        sink(&msg, path.as_deref());
    } else if n == limit {
        sink(&format!("ds: further events of this kind suppressed after {limit}"), None);
    }
}

/// Where a request's bytes come from.
#[derive(Debug, Clone, Copy)]
pub enum DsSource {
    /// A file proxy (one reference held by the snapshot) at a byte offset.
    File { file: usize, offset: u64 },
    /// Title memory.
    Memory(usize),
    /// Console physical pages: `array` points at the page handles, `offset` is the byte offset
    /// into the first page.
    Pages { array: usize, offset: usize },
}

/// Where a request's output goes.
#[derive(Debug, Clone, Copy)]
pub enum DsDestination {
    Memory(usize),
    /// Console physical pages (see [`DsSource::Pages`]).
    Pages { array: usize, offset: usize },
}

/// What happens between source and destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsTransform {
    /// Plain copy of `size` bytes.
    Copy,
    /// zlib (RFC 1950) or raw deflate (RFC 1951) inflate into `dst_size` bytes.
    Zlib,
    /// BCPack. Hamlet has no decoder of its own. With `HAMLET_BCPACK_DLL` pointing at a
    /// user-supplied codec DLL the request is decoded by it (`Submit(bcpack-decoded)`);
    /// otherwise the destination gets a neutral constant block per format
    /// ([`bcpack_fill_block`]), counted as `Submit(bcpack-placeholder-neutral-fill)`.
    BcPack { mode: u8 },
}

/// A validated snapshot of one request, executed on `Submit`.
pub enum DsRequest {
    /// `page_lists` owns copies of the source / destination page arrays taken at enqueue time
    /// (the `array` fields of [`DsSource::Pages`] / [`DsDestination::Pages`] point into them).
    Transfer {
        src: DsSource,
        size: u32,
        dst: DsDestination,
        dst_size: u32,
        transform: DsTransform,
        options: u64,
        page_lists: Vec<Vec<u64>>,
    },
    /// Rejected at enqueue time; the covering status entry gets `hr`.
    Failed { hr: HResult },
}

const fn hresult_from_win32(code: u32) -> HResult {
    if code == 0 { S_OK } else { (0x8007_0000 | (code & 0xFFFF)) as i32 }
}

/// `HRESULT_FROM_WIN32(ERROR_INVALID_HANDLE)`: the request's file was closed.
pub const DS_E_FILE_CLOSED: HResult = hresult_from_win32(6);
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: the compressed stream is corrupt.
pub const DS_E_INVALID_DATA: HResult = hresult_from_win32(13);
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the read runs past the end of the file.
pub const DS_E_HANDLE_EOF: HResult = hresult_from_win32(38);
/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)`: data does not fit the destination.
pub const DS_E_INSUFFICIENT_BUFFER: HResult = hresult_from_win32(122);
/// `INVALID_HANDLE_VALUE`.
pub const INVALID_HANDLE_VALUE: *mut c_void = usize::MAX as *mut c_void;

fn io_hresult(e: &std::io::Error) -> HResult {
    match (e.raw_os_error(), e.kind()) {
        (Some(code), _) => hresult_from_win32(code as u32),
        (None, std::io::ErrorKind::UnexpectedEof) => DS_E_HANDLE_EOF,
        _ => E_FAIL,
    }
}

pub struct DsStatusEntry {
    pub complete: AtomicBool,
    pub hr: AtomicI32,
}

/// Full size of Xbox `XG_RESOURCE_LAYOUT` (0x1B40 = 6976 bytes; H5 audit fix).
pub const XG_RESOURCE_LAYOUT_SIZE: usize = 0x1B40;

/// Verified Xbox GameInput HRESULT when no matching reading is available (`GAMEINPUT_E_READING_NOT_FOUND`).
pub const GAMEINPUT_E_READING_NOT_FOUND: HResult = 0x838A_0003u32 as i32;

pub enum ServiceState {
    XgComputer {
        desc: ResourceDesc,
    },
    DsFactory {
        debug_flags: AtomicU32,
        staging_buffer_size: AtomicU32,
    },
    DsQueue {
        pending: Mutex<Vec<DsPending>>,
        /// Serializes `Submit` execution so concurrent callers on the same queue never overtake
        /// earlier in-flight requests and complete a later status/signal/event prematurely.
        exec_lock: Mutex<()>,
        /// First failure among requests executed since the last status entry (`S_OK` if none).
        failed_since_status: AtomicI32,
        requests_total: AtomicU64,
        requests_failed: AtomicU64,
        submits: AtomicU64,
        error_event: Mutex<Option<OwnedEvent>>,
    },
    DsFile {
        path: String,
        size: u64,
        file: RwLock<Option<File>>,
        /// Companion `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` handle so parallel
        /// DirectStorage workers issue concurrent NVMe reads without Windows' synchronous-handle
        /// `FO_SYNCHRONOUS_IO` lock; `file` stays synchronous for `GetHandle()` compatibility.
        #[cfg(windows)]
        overlapped: RwLock<Option<File>>,
    },
    DsStatusArray {
        entries: Vec<DsStatusEntry>,
    },
    GameInput {
        next_callback_token: AtomicU64,
        /// The one gamepad this runtime reports (created on first use, one reference held).
        device: Mutex<usize>,
    },
    GameInputDevice {
        /// `GameInputDeviceInfo` (320 bytes) followed by its `GameInputGamepadInfo`.
        info: Box<GameInputDeviceInfoBlock>,
    },
    GameInputReading {
        kind: u32,
        sequence: u64,
        timestamp: u64,
        pad: crate::input::GamepadState,
        /// Device the reading came from (immortal while its GameInput lives).
        device: usize,
    },
}

/// Size of `GameInputDeviceInfo` on x64 (GameInput.h: 160 bytes of fields, 20 pointers).
pub const GAME_INPUT_DEVICE_INFO_BYTES: usize = 320;
/// Offset of `GameInputDeviceInfo::gamepadInfo`.
pub const GAME_INPUT_DEVICE_INFO_GAMEPAD_INFO: usize = 256;
/// What a reading from Hamlet's gamepad reports: controller axis/button/switch, gamepad and
/// UI navigation (`GameInputKindController | Gamepad | UiNavigation`).
pub const GAME_INPUT_PAD_KINDS: u32 = 0x0000_000E | 0x0004_0000 | 0x0100_0000;
/// `GameInputDeviceConnected | GameInputDeviceInputEnabled`.
pub const GAME_INPUT_PAD_STATUS: u32 = 0x1 | 0x2;
/// `GameInputBlockingEnumeration`.
pub const GAME_INPUT_BLOCKING_ENUMERATION: u32 = 2;

/// Stable storage behind `IGameInputDevice::GetDeviceInfo`.
#[repr(C, align(8))]
pub struct GameInputDeviceInfoBlock {
    pub info: [u8; GAME_INPUT_DEVICE_INFO_BYTES],
    /// `GameInputGamepadInfo`: 14 `GameInputLabel`s (left 0 = unknown).
    pub gamepad_info: [u32; 14],
}

impl GameInputDeviceInfoBlock {
    /// An Xbox Series controller (vendor 0x045E, product 0x0B12) with gamepad input.
    pub fn xbox_controller() -> Box<Self> {
        let mut b = Box::new(Self { info: [0; GAME_INPUT_DEVICE_INFO_BYTES], gamepad_info: [0; 14] });
        let i = &mut b.info;
        let put = |i: &mut [u8], o: usize, v: &[u8]| i[o..o + v.len()].copy_from_slice(v);
        put(i, 0, &(GAME_INPUT_DEVICE_INFO_BYTES as u32).to_le_bytes()); // infoSize
        put(i, 4, &0x045Eu16.to_le_bytes()); // vendorId
        put(i, 6, &0x0B12u16.to_le_bytes()); // productId
        put(i, 8, &0x0100u16.to_le_bytes()); // revisionNumber
        put(i, 12, &0x0001u16.to_le_bytes()); // usage.page (generic desktop)
        put(i, 14, &0x0005u16.to_le_bytes()); // usage.id (gamepad)
        put(i, 16, &1u16.to_le_bytes()); // hardwareVersion.major
        put(i, 24, &5u16.to_le_bytes()); // firmwareVersion.major
        // deviceId / deviceRootId (APP_LOCAL_DEVICE_ID, 32 bytes each): fixed, non-zero.
        for k in 0..32 {
            i[32 + k] = 0x48 ^ (k as u8).wrapping_mul(29);
            i[64 + k] = 0x48 ^ (k as u8).wrapping_mul(29);
        }
        put(i, 96, &1i32.to_le_bytes()); // deviceFamily = GameInputFamilyXboxOne
        put(i, 104, &GAME_INPUT_PAD_KINDS.to_le_bytes()); // supportedInput
        put(i, 108, &0xFu32.to_le_bytes()); // supportedRumbleMotors (low/high freq, triggers)
        let gp = b.gamepad_info.as_ptr() as u64;
        b.info[GAME_INPUT_DEVICE_INFO_GAMEPAD_INFO..GAME_INPUT_DEVICE_INFO_GAMEPAD_INFO + 8].copy_from_slice(&gp.to_le_bytes());
        b
    }
}

impl Drop for ServiceState {
    fn drop(&mut self) {
        match self {
            ServiceState::DsQueue { pending, .. } => {
                if let Ok(list) = pending.get_mut() {
                    for p in list.drain(..) {
                        release_pending(p);
                    }
                }
            }
            ServiceState::GameInput { device, .. } => {
                let d = std::mem::take(device.get_mut().unwrap_or_else(|e| e.into_inner()));
                unsafe { proxy::com_release(d as *mut c_void) };
            }
            _ => {}
        }
    }
}

fn release_pending(p: DsPending) {
    match p {
        DsPending::Request(DsRequest::Transfer { src: DsSource::File { file, .. }, .. }) => unsafe {
            proxy::com_release(file as *mut c_void)
        },
        DsPending::Request(_) => 0,
        DsPending::Status { array, .. } => unsafe { proxy::com_release(array as *mut c_void) },
        DsPending::Signal { fence, .. } => unsafe { proxy::com_release(fence as *mut c_void) },
        DsPending::SetEvent { .. } => 0,
    };
}

unsafe fn svc<'a>(this: *mut c_void) -> &'a ServiceState {
    match unsafe { &obj(this).state } {
        ProxyState::Service(s) => s,
        _ => unreachable!("service vtable on other object"),
    }
}

/// Finish a create call: hand the proxy out or propagate the failure (nulling `ppv`).
///
/// # Safety
/// `ppv` must be null or writable.
pub unsafe fn finish(r: Result<*mut c_void, HResult>, ppv: *mut *mut c_void) -> HResult {
    match r {
        Ok(p) => unsafe { proxy::hand_out(p, ppv) },
        Err(e) => {
            unsafe { proxy::null_out(ppv) };
            e
        }
    }
}

impl D3D12XRuntime {
    fn new_service(&self, fam: usize, kind: &'static str, vtbl: *const c_void, st: ServiceState) -> *mut c_void {
        self.new_proxy(fam, kind, vtbl, std::ptr::null_mut(), ProxyState::Service(st))
    }

    pub fn create_texture_computer(&self, desc: ResourceDesc) -> *mut c_void {
        self.telemetry.record("XGCreateTextureComputer");
        diag_log(|| format!("xg create {}", desc_text(&desc)));
        static SITE: AtomicUsize = AtomicUsize::new(0);
        ds_event(&SITE, 320, || {
            (
                format!(
                    "XG CreateTextureComputer dim={} format={} {}x{}x{} mips={} samples={} layout={} flags={:#x}",
                    desc.dimension, desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels,
                    desc.sample_desc.count, desc.layout, desc.flags
                ),
                None,
            )
        });
        self.new_service(
            iface::XG_TEXTURE_COMPUTER,
            "XGTextureAddressComputer",
            XG_VTBL.as_ptr(),
            ServiceState::XgComputer { desc },
        )
    }

    pub fn create_dstorage_factory(&self) -> *mut c_void {
        self.telemetry.record("DStorageGetFactory");
        self.new_service(
            iface::DSTORAGE_FACTORY,
            "IDStorageFactoryX",
            DS_FACTORY_VTBL.as_ptr(),
            ServiceState::DsFactory { debug_flags: AtomicU32::new(0), staging_buffer_size: AtomicU32::new(32 << 20) },
        )
    }

    pub fn create_game_input(&self) -> *mut c_void {
        self.telemetry.record("GameInputCreate");
        crate::input::init();
        self.new_service(
            iface::GAME_INPUT,
            "IGameInput",
            GAME_INPUT_VTBL.as_ptr(),
            ServiceState::GameInput { next_callback_token: AtomicU64::new(1), device: Mutex::new(0) },
        )
    }

    pub(crate) fn create_generic_com(&self, kind: &'static str) -> *mut c_void {
        self.new_proxy(iface::GENERIC_UNKNOWN, kind, GENERIC_VTBL.as_ptr(), std::ptr::null_mut(), ProxyState::None)
    }

    fn status_entry<'a>(&self, array: *mut c_void, index: u32) -> Option<&'a DsStatusEntry> {
        match self.proxy_of(array, iface::DSTORAGE_STATUS_ARRAY).map(|o| &o.state) {
            Some(ProxyState::Service(ServiceState::DsStatusArray { entries })) => entries.get(index as usize),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Generic IUnknown + logged fallback vtable (32 slots, for auxiliary COM interfaces)
// ---------------------------------------------------------------------------------------------

define_fallback!(generic_unimpl_slot, generic_named_slot, iface::GENERIC_UNKNOWN);

pub static GENERIC_VTBL: RawVtbl<32> = {
    let mut t = fallback_slots!(generic_unimpl_slot, 32);
    proxy::fill_unknown(&mut t);
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// XGTextureAddressComputer (24 slots: IUnknown + GetResourceLayout + logged)
// ---------------------------------------------------------------------------------------------

define_fallback!(xg_unimpl_slot, xg_named_slot, iface::XG_TEXTURE_COMPUTER);

fn compute_xg_mip_offsets(desc: &ResourceDesc) -> (u64, u64, u32, Vec<(u64, crate::resource::SubresourceInfo)>) {
    let mips = crate::resource::mip_count(desc).clamp(1, 15);
    let arr = if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        desc.depth_or_array_size.max(1) as u64
    };
    let mut off = 0u64;
    let mut list = Vec::with_capacity(mips as usize);
    for m in 0..mips {
        let info = crate::resource::subresource_info(desc, m);
        off = off.div_ceil(crate::resource::TEXTURE_DATA_PLACEMENT_ALIGNMENT)
            * crate::resource::TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        list.push((off, info));
        off += info.size_in_bytes.saturating_mul(arr);
    }
    let align = crate::resource::RESOURCE_PLACEMENT_ALIGNMENT;
    let total = off.max(align).div_ceil(align) * align;
    (total, align, mips, list)
}

/// Fill the full verified 0x1B40-byte `XG_RESOURCE_LAYOUT` structure (H5 audit fix).
unsafe extern "system" fn xg_get_resource_layout(this: *mut c_void, out: *mut u8) -> HResult {
    unsafe { rec(this, "GetResourceLayout") };
    if !proxy::plausible_ptr(out) {
        return E_INVALIDARG;
    }
    let ServiceState::XgComputer { desc } = (unsafe { svc(this) }) else {
        return E_FAIL;
    };
    let (size_bytes, base_align, mips, mip_list) = compute_xg_mip_offsets(desc);
    let (bpb, _) = crate::resource::format_block_info(desc.format);
    diag_log(|| {
        let sizes: Vec<String> = mip_list.iter().map(|(o, i)| format!("{o:#x}+{:#x}", i.size_in_bytes)).collect();
        format!("xg layout {} size={size_bytes:#x} mips=[{}]", desc_text(desc), sizes.join(","))
    });
    static SITE: AtomicUsize = AtomicUsize::new(0);
    ds_event(&SITE, 64, || {
        let sizes: Vec<String> = mip_list.iter().map(|(o, i)| format!("{o:#x}+{:#x}", i.size_in_bytes)).collect();
        (format!("XG GetResourceLayout format={} {}x{} size={size_bytes:#x} mips=[{}]", desc.format, desc.width, desc.height, sizes.join(",")), None)
    });
    unsafe {
        std::ptr::write_bytes(out, 0, XG_RESOURCE_LAYOUT_SIZE);
        // Header: SizeBytes(+0x00), BaseAlignmentBytes(+0x08), MipLevels(+0x10), Planes(+0x14), Dimension(+0x1B38)
        (out.add(0x00) as *mut u64).write_unaligned(size_bytes);
        (out.add(0x08) as *mut u64).write_unaligned(base_align);
        (out.add(0x10) as *mut u32).write_unaligned(mips);
        (out.add(0x14) as *mut u32).write_unaligned(1);
        (out.add(0x1B38) as *mut u32).write_unaligned(desc.dimension);
        // Plane[0] at +0x18 (stride 0x6C8)
        let p0 = out.add(0x18);
        (p0.add(0x08) as *mut u64).write_unaligned(size_bytes);
        (p0.add(0x10) as *mut u64).write_unaligned(size_bytes);
        (p0.add(0x20) as *mut u64).write_unaligned(base_align);
        (p0.add(0x28) as *mut u32).write_unaligned(bpb);
        (p0.add(0x2C) as *mut u32).write_unaligned(mips);
        // Plane[0].MipLayout[m] at p0 + 0x38 + m*0x70
        for (m, (moff, info)) in mip_list.iter().enumerate() {
            let ml = p0.add(0x38 + m * 0x70);
            let fp = info.footprint;
            (ml.add(0x00) as *mut u64).write_unaligned(info.size_in_bytes);
            (ml.add(0x08) as *mut u64).write_unaligned(*moff);
            (ml.add(0x10) as *mut u64).write_unaligned(info.size_in_bytes);
            (ml.add(0x18) as *mut u32).write_unaligned(fp.row_pitch / bpb.max(1));
            (ml.add(0x1C) as *mut u32).write_unaligned(fp.row_pitch);
            (ml.add(0x20) as *mut u32).write_unaligned(256);
            (ml.add(0x24) as *mut u32).write_unaligned(fp.width);
            (ml.add(0x28) as *mut u32).write_unaligned(fp.height);
            (ml.add(0x2C) as *mut u32).write_unaligned(fp.depth);
            (ml.add(0x30) as *mut u32).write_unaligned(fp.width);
            (ml.add(0x34) as *mut u32).write_unaligned(fp.height);
            (ml.add(0x38) as *mut u32).write_unaligned(fp.width);
            (ml.add(0x3C) as *mut u32).write_unaligned(fp.height);
            (ml.add(0x40) as *mut u32).write_unaligned(fp.depth);
            (ml.add(0x44) as *mut u32).write_unaligned(desc.sample_desc.count.max(1));
        }
    }
    S_OK
}

unsafe extern "system" fn xg_get_resource_size_bytes(this: *mut c_void) -> u64 {
    unsafe { rec(this, "GetResourceSizeBytes") };
    match unsafe { svc(this) } {
        ServiceState::XgComputer { desc } => {
            let s = compute_xg_mip_offsets(desc).0;
            diag_log(|| format!("xg sizebytes {} -> {s:#x}", desc_text(desc)));
            s
        }
        _ => 0,
    }
}

unsafe extern "system" fn xg_get_resource_base_alignment_bytes(this: *mut c_void) -> u64 {
    unsafe { rec(this, "GetResourceBaseAlignmentBytes") };
    crate::resource::RESOURCE_PLACEMENT_ALIGNMENT
}

unsafe extern "system" fn xg_get_mip_level_offset_bytes(this: *mut c_void, _plane: u32, mip: u32) -> u64 {
    unsafe { rec(this, "GetMipLevelOffsetBytes") };
    match unsafe { svc(this) } {
        ServiceState::XgComputer { desc } => {
            let off = compute_xg_mip_offsets(desc).3.get(mip as usize).map(|(off, _)| *off).unwrap_or(0);
            diag_log(|| format!("xg mipoffset {} mip={mip} -> {off:#x}", desc_text(desc)));
            off
        }
        _ => 0,
    }
}

/// `UINT64 GetTexelElementOffsetBytes(Plane, MipLevel, X, Y, ZOrSlice, Sample, pBitPosition)`
/// (slot 6): byte offset of one element (texel, or block for block-compressed formats) in the
/// same linear layout `GetResourceLayout` reports — mip-major, array slices of a mip
/// back to back, rows at the mip's row pitch. `*pBitPosition` is 0 (elements are whole bytes).
unsafe extern "system" fn xg_get_texel_element_offset_bytes(
    this: *mut c_void,
    _plane: u32,
    mip: u32,
    x: u64,
    y: u32,
    z_or_slice: u32,
    _sample: u32,
    bit_position: *mut u32,
) -> u64 {
    unsafe { rec(this, "GetTexelElementOffsetBytes") };
    if proxy::plausible_ptr(bit_position) {
        unsafe { bit_position.write_unaligned(0) };
    }
    let ServiceState::XgComputer { desc } = (unsafe { svc(this) }) else { return 0 };
    let (_, _, _, mips) = compute_xg_mip_offsets(desc);
    let Some((mip_off, info)) = mips.get(mip as usize) else { return 0 };
    let row_pitch = info.footprint.row_pitch as u64;
    let slice = if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
        row_pitch * info.num_rows as u64
    } else {
        info.size_in_bytes
    };
    let off = mip_off + z_or_slice as u64 * slice + y as u64 * row_pitch + x * info.bytes_per_block.max(1) as u64;
    static SITE: AtomicUsize = AtomicUsize::new(0);
    ds_event(&SITE, 48, || {
        (
            format!(
                "XG GetTexelElementOffsetBytes format={} {}x{}x{} mips={} mip={mip} x={x} y={y} z={z_or_slice} -> {off:#x}",
                desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels
            ),
            None,
        )
    });
    off
}

/// `HAMLET_XG_INTO_TILE_3D=0`: `CopyIntoSubresource` writes `0x105` 3D textures in Hamlet's
/// linear layout, as before m6 p3m12 (A/B check).
fn into_tiles_volumes() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_XG_INTO_TILE_3D").map_or(true, |v| v != "0"))
}

/// Mip 0 of a `0x105` (4 KiB swizzled) 3D texture written from linear rows, the inverse of
/// [`crate::volsrc::volume_linear`]: the sampled-volume reader detiles this layout (m6 p3m11),
/// so a volume the title fills through `CopyIntoSubresource` has to be stored swizzled too.
/// `None` when the format or shape is not one the reader handles, or memory is not writable.
unsafe fn copy_into_swizzled_volume(desc: &ResourceDesc, tiled_base: *mut u8, linear: *const u8, row_pitch: u64, slice_pitch: u64) -> Option<u64> {
    let bpp = crate::volsrc::texel_bytes(desc.format)? as usize;
    let (bw, bh, bd) = crate::volsrc::swizzled_4k_block_dims(bpp)?;
    let (w, h, d) = (desc.width as usize, desc.height as usize, (desc.depth_or_array_size as usize).max(1));
    let lead = crate::volsrc::swizzled_4k_mip0_block_offset(desc, bw, bh, bd) * 4096;
    let span = lead + w.div_ceil(bw) * h.div_ceil(bh) * d.div_ceil(bd) * 4096;
    // The surface is read, patched and written back in one piece: a texel of mip 0 never
    // shares its bytes with another, but both ends are checked before anything is stored.
    let mut surface = sys::try_read(tiled_base as usize, span)?;
    for z in 0..d {
        for y in 0..h {
            let src = sys::try_read(linear as usize + z * slice_pitch as usize + y * row_pitch as usize, w * bpp)?;
            for x in 0..w {
                let off = lead + crate::volsrc::swizzled_4k_offset(desc, bpp, x, y, z)?;
                surface.get_mut(off..off + bpp)?.copy_from_slice(&src[x * bpp..(x + 1) * bpp]);
            }
        }
    }
    sys::try_write(tiled_base as usize, &surface).then_some((w * h * d * bpp) as u64)
}

/// 8 — `CopyIntoSubresource(pTiledResourceBaseAddress, Plane, Subresource, pLinearData,
/// RowPitchBytes, SlicePitchBytes)`. Linear layouts and layouts Hamlet reads as linear are
/// stored in the placement `GetResourceLayout` reports; mip 0 of a `0x105` 3D texture is stored
/// swizzled ([`copy_into_swizzled_volume`]).
unsafe extern "system" fn xg_copy_into_subresource(
    this: *mut c_void,
    tiled_base: *mut u8,
    _plane: u32,
    subresource: u32,
    linear_data: *const u8,
    row_pitch: u32,
    slice_pitch: u32,
) -> HResult {
    unsafe { rec(this, "CopyIntoSubresource") };
    crate::callring::amend_args([tiled_base as u64, subresource as u64, linear_data as u64]);
    if !proxy::plausible_ptr(tiled_base) || !proxy::plausible_ptr(linear_data) {
        crate::hwstate::note(|| "CopyIntoSubresource bad-pointer".to_string());
        return E_INVALIDARG;
    }
    let ServiceState::XgComputer { desc } = (unsafe { svc(this) }) else {
        return E_FAIL;
    };
    if let Some(t) = crate::trace::on() {
        t.xg_copy_into_subresource(desc, tiled_base as usize, subresource, linear_data as usize, row_pitch, slice_pitch);
    }
    let (total_size, _align, mips, mip_list) = compute_xg_mip_offsets(desc);
    // Sampled textures over the destination are re-checked on the next present.
    unsafe { rt(this) }.gpu.mark_sampled_dirty(tiled_base as u64, total_size, "CopyIntoSubresource");
    let mips = mips.max(1);
    let mip = (subresource % mips) as usize;
    let slice = (subresource / mips) as u64;
    let Some((moff, info)) = mip_list.get(mip) else {
        return E_INVALIDARG;
    };
    let dst_sub_off = moff.saturating_add(slice.saturating_mul(info.size_in_bytes));
    let dst_row_pitch = info.footprint.row_pitch as u64;
    let src_row_pitch = if row_pitch == 0 { info.row_size_in_bytes } else { row_pitch as u64 };
    let copy_row = info.row_size_in_bytes.min(src_row_pitch).min(dst_row_pitch) as usize;
    let depth = info.footprint.depth.max(1) as u64;
    let dst_slice_pitch = dst_row_pitch.saturating_mul(info.num_rows as u64);
    let src_slice_pitch = if slice_pitch == 0 {
        src_row_pitch.saturating_mul(info.num_rows as u64)
    } else {
        slice_pitch as u64
    };
    let swizzled_volume = desc.dimension == RESOURCE_DIMENSION_TEXTURE3D && desc.layout == 0x105 && mip == 0 && into_tiles_volumes();
    if swizzled_volume && total_size > 0 {
        crate::mirror_sync::prepare_kernel_write_target(tiled_base as usize, total_size as usize);
    }
    let stored = if swizzled_volume { unsafe { copy_into_swizzled_volume(desc, tiled_base, linear_data, src_row_pitch, src_slice_pitch) } } else { None };
    let how = match (swizzled_volume, stored) {
        (true, Some(_)) => "swizzled-3d",
        (true, None) => "linear (swizzled store not possible)",
        _ => "linear",
    };
    crate::hwstate::note(|| format!("CopyIntoSubresource layout={:#x} dim={} stored {how}", desc.layout, desc.dimension));
    static SITE: AtomicU32 = AtomicU32::new(0);
    if !matches!(desc.layout, 0 | 0x100) && crate::hwstate::first(&SITE, 16) {
        eprintln!(
            "[hamlet-d3d12x] XG CopyIntoSubresource {} base={:#x} sub={subresource} src={:#x} row_pitch={row_pitch:#x} slice_pitch={slice_pitch:#x} frame={} stored {how}",
            desc_text(desc),
            tiled_base as usize,
            linear_data as usize,
            crate::vk_bridge::present_count()
        );
    }
    if stored.is_some() {
        if total_size > 0 {
            crate::mirror_sync::mark_host_range_tier2_dirty(tiled_base as u64, total_size);
        }
        return S_OK;
    }
    if copy_row > 0 {
        let dst_len = total_size.saturating_sub(dst_sub_off);
        if dst_len > 0 {
            crate::mirror_sync::prepare_kernel_write_target(
                (tiled_base as usize).saturating_add(dst_sub_off as usize),
                dst_len as usize,
            );
        }
        for z in 0..depth {
            for y in 0..info.num_rows as u64 {
                let d_off = dst_sub_off
                    .saturating_add(z.saturating_mul(dst_slice_pitch))
                    .saturating_add(y.saturating_mul(dst_row_pitch));
                if d_off.saturating_add(copy_row as u64) > total_size {
                    break;
                }
                let s_off = z
                    .saturating_mul(src_slice_pitch)
                    .saturating_add(y.saturating_mul(src_row_pitch));
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        linear_data.add(s_off as usize),
                        tiled_base.add(d_off as usize),
                        copy_row,
                    );
                }
            }
        }
        crate::pagetrack::record_range(
            tiled_base as u64 + dst_sub_off,
            total_size.saturating_sub(dst_sub_off),
            crate::pagetrack::WriterKind::XgCopy,
        );
        crate::mirror_sync::mark_host_range_tier2_dirty(
            tiled_base as u64 + dst_sub_off,
            total_size.saturating_sub(dst_sub_off),
        );
    }
    S_OK
}

/// One subresource read back from a resource's memory as tightly packed rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubresourceRows {
    /// `row_bytes * rows * depth` bytes.
    pub data: Vec<u8>,
    pub row_bytes: usize,
    /// Rows per depth slice (block rows for block-compressed formats).
    pub rows: usize,
    pub depth: usize,
    /// How the source was laid out: `"linear"`, `"gfx10-swizzled"` or `"gfx10-swizzled-3d"`.
    pub source: &'static str,
}

/// Read `subresource` (`mip + slice * mips`) of a texture `desc` out of the resource memory.
/// `read(offset, len)` returns the bytes at `offset` from the resource's first byte, or `None`
/// when they cannot be read.
///
/// * Linear layouts (`0`, `0x100`): the exact inverse of `CopyIntoSubresource`, i.e. the
///   placement `GetResourceLayout` reports ([`compute_xg_mip_offsets`]).
/// * GFX10 swizzled 2D / 1D textures (`0x105`, `0x109`, `0x10A`): detiled with the plan the
///   sampled-texture reader uses ([`crate::texsrc::plan_texture`]), so both see the same texels.
/// * `0x105` 3D textures: mip 0 through [`crate::volsrc::volume_linear`].
///
/// Anything else is an `Err` naming the reason; nothing is guessed.
pub fn xg_subresource_rows(desc: &ResourceDesc, subresource: u32, read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) -> Result<SubresourceRows, &'static str> {
    use crate::gfx10_tiling::SwMode;
    use crate::texsrc::{SRV_DIM_TEXTURE1DARRAY, SRV_DIM_TEXTURE2DARRAY, SrvView, UploadPlan};
    if desc.dimension == RESOURCE_DIMENSION_BUFFER || desc.dimension == 0 {
        return Err("not-a-texture");
    }
    if desc.sample_desc.count > 1 {
        return Err("multisampled");
    }
    let (total_size, _align, mips, mip_list) = compute_xg_mip_offsets(desc);
    let mips = mips.max(1);
    let (mip, slice) = (subresource % mips, subresource / mips);
    let three_d = desc.dimension == RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { (desc.depth_or_array_size as u32).max(1) };
    if slice >= slices {
        return Err("subresource-out-of-range");
    }
    let swizzled = SwMode::from_layout(desc.layout).is_some() && crate::texsrc::detile_enabled();
    if swizzled && !three_d {
        let dim = if desc.dimension == 2 { SRV_DIM_TEXTURE1DARRAY } else { SRV_DIM_TEXTURE2DARRAY };
        let view = SrvView { format: 0, dim, most_detailed: mip, mip_levels: 1, first_slice: slice, array_size: 1, plane_slice: 0 };
        let planned = crate::texsrc::plan_texture(desc, Some(view), u64::MAX, true)?;
        let UploadPlan::Tiled { eq, subs } = &planned.plan else { return Err("swizzled-plan-not-tiled") };
        let place = subs.first().ok_or("swizzled-plan-empty")?.place;
        let raw = read(0, planned.plan.span()).ok_or("source-unreadable")?;
        let data = planned.plan.pack(&raw).map_err(|_| "source-short")?;
        return Ok(SubresourceRows { data, row_bytes: (place.w * eq.bpe()) as usize, rows: place.h as usize, depth: 1, source: "gfx10-swizzled" });
    }
    if swizzled {
        let bpp = crate::volsrc::texel_bytes(desc.format).ok_or("3d-format")?;
        if mip != 0 || !crate::volsrc::layout_supported(desc.layout, bpp) {
            return Err("3d-swizzled-mip-or-layout");
        }
        let (bw, bh, bd) = crate::volsrc::swizzled_4k_block_dims(bpp as usize).ok_or("3d-format")?;
        let (w, h, d) = (desc.width as usize, desc.height as usize, (desc.depth_or_array_size as usize).max(1));
        let blocks = w.div_ceil(bw) * h.div_ceil(bh) * d.div_ceil(bd);
        let lead = crate::volsrc::swizzled_4k_mip0_block_offset(desc, bw, bh, bd);
        // The surface with its leading mip-tail blocks, or (a resource that holds mip 0 only)
        // just the mip 0 blocks: `volume_linear` tells the two apart by length.
        let raw = read(0, ((lead + blocks) * 4096) as u64).or_else(|| read(0, (blocks * 4096) as u64)).ok_or("source-unreadable")?;
        let data = crate::volsrc::volume_linear(&raw, desc).ok_or("source-short")?;
        return Ok(SubresourceRows { data, row_bytes: w * bpp as usize, rows: h, depth: d, source: "gfx10-swizzled-3d" });
    }
    if !matches!(desc.layout, 0 | 0x100) {
        return Err("layout-unsupported");
    }
    let (moff, info) = mip_list.get(mip as usize).ok_or("subresource-out-of-range")?;
    let row_pitch = info.footprint.row_pitch as u64;
    let (row_bytes, rows, depth) = (info.row_size_in_bytes.min(row_pitch), info.num_rows as u64, info.footprint.depth.max(1) as u64);
    let start = moff + slice as u64 * info.size_in_bytes;
    let span = if rows == 0 || row_bytes == 0 { 0 } else { (depth * rows - 1) * row_pitch + row_bytes };
    if span == 0 || start + span > total_size {
        return Err("subresource-out-of-range");
    }
    let raw = read(start, span).ok_or("source-unreadable")?;
    let mut data = Vec::with_capacity((row_bytes * rows * depth) as usize);
    for r in 0..depth * rows {
        let a = (r * row_pitch) as usize;
        data.extend_from_slice(&raw[a..a + row_bytes as usize]);
    }
    Ok(SubresourceRows { data, row_bytes: row_bytes as usize, rows: rows as usize, depth: depth as usize, source: "linear" })
}

/// Write `rows` into the caller's linear buffer at `row_pitch` / `slice_pitch` (0 = tight).
/// `write(offset, bytes)` returns `false` when the destination is not writable. Returns the
/// bytes written, or `None` when a write failed.
pub fn xg_store_rows(rows: &SubresourceRows, row_pitch: u32, slice_pitch: u32, write: &mut dyn FnMut(u64, &[u8]) -> bool) -> Option<u64> {
    let dst_row = if row_pitch == 0 { rows.row_bytes as u64 } else { row_pitch as u64 };
    let dst_slice = if slice_pitch == 0 { dst_row * rows.rows as u64 } else { slice_pitch as u64 };
    let n = rows.row_bytes.min(dst_row as usize);
    let mut written = 0u64;
    if n == 0 {
        return Some(0);
    }
    for z in 0..rows.depth {
        for y in 0..rows.rows {
            let s = (z * rows.rows + y) * rows.row_bytes;
            if !write(z as u64 * dst_slice + y as u64 * dst_row, &rows.data[s..s + n]) {
                return None;
            }
            written += n as u64;
        }
    }
    Some(written)
}

/// FNV-1a of up to the first 64 KiB at `addr` (`None` when unreadable), for the first-calls log.
fn peek_hash(addr: usize, len: u64) -> Option<u64> {
    let b = sys::try_read(addr, len.clamp(1, 65536) as usize)?;
    Some(b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3)))
}

/// Arguments of a `CopyFromSubresource` call, decoded from its raw argument slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyFromArgs {
    /// The caller's linear destination buffer.
    pub linear: u64,
    /// First byte of the tiled resource.
    pub tiled: u64,
    pub plane: u32,
    pub subresource: u32,
    pub row_pitch: u32,
    pub slice_pitch: u32,
}

/// Decode the seven integer argument slots after `this` (`rdx`, `r8`, `r9`, then four stack
/// slots) of `CopyFromSubresource`.
///
/// **Measured shape** (m6 p3m12 runs d1 and d2, both calls of each run): `rdx` = a pointer into
/// ordinary title memory (all zeros before the first call of d2), `r8` = 0, `r9` = 0, stack
/// slot 0 = 0, stack slot 1 = a page-aligned pointer into plain CPU memory, stack slot 2 = the
/// row pitch of the subresource in bytes (`0x800` for a 512-wide BC7 mip 0, `0x100` for a
/// 128-wide BC1 mip 0), stack slot 3 = rows times that pitch (`0x40000`, `0x2000`). So the call
/// has one more parameter than `CopyIntoSubresource`, and the destination comes first:
///
/// `CopyFromSubresource(pLinearData, Plane, Subresource, <0>, pTiledResourceBaseAddress,
/// RowPitchBytes, SlicePitchBytes)`
///
/// The meaning of the fourth parameter is not known: only 0 was seen (with `r9` also 0, a mip
/// level / array slice pair and a subresource index / null pointer pair are indistinguishable).
/// Any other value is refused rather than interpreted. The upper halves of the 32-bit slots are
/// not defined by the calling convention (d2: `0x25b00000800` in the row-pitch slot) and are
/// masked off.
pub fn decode_copy_from(raw: &[u64; 7]) -> Result<CopyFromArgs, &'static str> {
    let ptr = |v: u64| v >= proxy::MIN_PLAUSIBLE_PTR as u64;
    if !ptr(raw[0]) || !ptr(raw[4]) {
        return Err("bad-pointer");
    }
    if raw[3] as u32 != 0 {
        return Err("unknown-fourth-argument");
    }
    Ok(CopyFromArgs { linear: raw[0], tiled: raw[4], plane: raw[1] as u32, subresource: raw[2] as u32, row_pitch: raw[5] as u32, slice_pitch: raw[6] as u32 })
}

/// 9 — `CopyFromSubresource`: read one subresource of a tiled resource into the caller's linear
/// buffer ([`decode_copy_from`] for the argument order, [`xg_subresource_rows`] for the layouts
/// served). The slot is not in a public header; the first 16 calls are logged with every raw
/// argument slot, what Hamlet knows about both pointers, the source layout and a hash of the
/// destination before and after.
///
/// Until m6 p3m12 this slot returned `S_OK` without writing, so the title went on to read
/// whatever its buffer held (systematic audit, finding 6). A call that cannot be served now
/// fails with `E_FAIL` and a log line, and writes nothing.
unsafe extern "system" fn xg_copy_from_subresource(this: *mut c_void, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64) -> HResult {
    unsafe { rec(this, "CopyFromSubresource") };
    let raw = [a1, a2, a3, a4, a5, a6, a7];
    crate::callring::amend_args([a1, a3, a5]);
    let ServiceState::XgComputer { desc } = (unsafe { svc(this) }) else {
        return E_FAIL;
    };
    static SITE: AtomicU32 = AtomicU32::new(0);
    let log = crate::hwstate::first(&SITE, 16);
    let rt = unsafe { rt(this) };
    // What Hamlet knows about an address: a registered texture resource, a GPU-only
    // reservation, or pool pages mapped there.
    let known = |p: u64| rt.gpu.texture_at(p).is_some() || sys::gpu_only_reservation_of(p as usize).is_some() || rt.texsrc.any_mapped(p, 1);
    let args = decode_copy_from(&raw).and_then(|a| {
        // The destination must not be resource memory while the source is not: that would be
        // the two pointers the other way round.
        if known(a.linear) && !known(a.tiled) { Err("pointer-roles-unclear") } else { Ok(a) }
    });
    let mut span = 0u64;
    let result = args.and_then(|a| {
        // Page-mapped (reserved) resources are read through their pool pages.
        let read = |off: u64, len: u64| {
            let va = a.tiled + off;
            sys::try_read(va as usize, len as usize).or_else(|| rt.texsrc.gather(va, len))
        };
        let rows = xg_subresource_rows(desc, a.subresource, &read)?;
        let dst_row = if a.row_pitch == 0 { rows.row_bytes as u64 } else { a.row_pitch as u64 };
        let dst_slice = if a.slice_pitch == 0 { dst_row * rows.rows as u64 } else { a.slice_pitch as u64 };
        span = (rows.depth as u64).saturating_sub(1) * dst_slice + (rows.rows as u64).saturating_sub(1) * dst_row + rows.row_bytes.min(dst_row as usize) as u64;
        // Pin & unprotect any Tier 3 / VramGpuDirty mirror tracking across probing & `WriteProcessMemory`.
        let io_guard = crate::mirror_sync::begin_kernel_write_target(a.linear as usize, span.max(1) as usize);
        // The whole destination is checked before the first byte is written.
        if sys::try_read(a.linear as usize, span.max(1) as usize).is_none() {
            io_guard.finish(0);
            return Err("destination-unreadable");
        }
        let before = if log { peek_hash(a.linear as usize, span) } else { None };
        let Some(n) = xg_store_rows(&rows, a.row_pitch, a.slice_pitch, &mut |off, bytes| {
            sys::try_write(a.linear as usize + off as usize, bytes)
        }) else {
            io_guard.finish(0);
            return Err("destination-not-writable");
        };
        io_guard.finish(span as usize);
        if span > 0 {
            crate::pagetrack::record_range(a.linear, span, crate::pagetrack::WriterKind::XgCopy);
            crate::mirror_sync::mark_host_range_tier2_dirty(a.linear, span);
        }
        let after = if log { peek_hash(a.linear as usize, span) } else { None };
        Ok((rows.source, format!("source={} rows={}x{}x{} wrote={n:#x} dst_hash {before:x?} -> {after:x?}", rows.source, rows.row_bytes, rows.rows, rows.depth)))
    });
    let hr = if result.is_ok() { S_OK } else { E_FAIL };
    crate::hwstate::note(|| format!("CopyFromSubresource layout={:#x} dim={} -> {}", desc.layout, desc.dimension, result.as_ref().map_or_else(|e| *e, |r| r.0)));
    static FAILS: AtomicU32 = AtomicU32::new(0);
    if log || (hr != S_OK && crate::hwstate::first(&FAILS, 32)) {
        let detail = match &result {
            Ok((_, d)) => d.clone(),
            Err(why) => format!("not-served: {why}"),
        };
        eprintln!(
            "[hamlet-d3d12x] XG CopyFromSubresource {} raw=[{:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}] rdx: {} resource={} | slot1: {} resource={} frame={} -> {hr:#x} {detail}",
            desc_text(desc),
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            rt.gpu.describe_host(a1),
            known(a1),
            rt.gpu.describe_host(a5),
            known(a5),
            crate::vk_bridge::present_count()
        );
    }
    hr
}

/// 64 KiB standard tile shape `(w, h, d)` in texels for `desc` (public D3D12 standard
/// swizzle shapes; buffers are 65,536 x 1 x 1).
pub fn standard_tile_shape(desc: &ResourceDesc) -> (u32, u32, u32) {
    if desc.dimension == RESOURCE_DIMENSION_BUFFER {
        return (65536, 1, 1);
    }
    let (bpb, block) = crate::resource::format_block_info(desc.format);
    let three_d = desc.dimension == RESOURCE_DIMENSION_TEXTURE3D;
    let (w, h, d) = match (bpb, three_d) {
        (1, false) => (256, 256, 1),
        (2, false) => (256, 128, 1),
        (8, false) => (128, 64, 1),
        (16, false) => (64, 64, 1),
        (1, true) => (64, 32, 32),
        (2, true) => (32, 32, 32),
        (8, true) => (32, 16, 16),
        (16, true) => (16, 16, 16),
        (_, true) => (32, 32, 16),
        _ => (128, 128, 1),
    };
    (w * block, h * block, d)
}

/// `(standard mips, packed mips, tiles per standard mip, tiles for the packed tail)` of one
/// array slice.
pub fn tiling_per_slice(desc: &ResourceDesc) -> (u32, u32, Vec<(u32, u16, u16)>, u32) {
    let (tw, th, td) = standard_tile_shape(desc);
    if desc.dimension == RESOURCE_DIMENSION_BUFFER {
        let n = desc.width.div_ceil(65536).min(u32::MAX as u64) as u32;
        return (1, 0, vec![(n, 1, 1)], 0);
    }
    let mips = crate::resource::mip_count(desc).max(1);
    // 64 KiB swizzled 2D textures: the GFX10 surface layout itself. The standard mips are the
    // mips before the hardware tail (`first_tail`), each a grid of whole 64 KiB blocks; the
    // packed region is the one tail block (`gfx10_tiling`, `m6_assert_and_watchdog_spec.md`
    // 1.6 A).
    if gfx10_tile_counts_enabled()
        && let Some(l) = gfx10_slice_layout(desc)
    {
        let standard: Vec<(u32, u16, u16)> = l.mips[..l.first_tail as usize]
            .iter()
            .map(|p| (p.pitch_blocks, p.height_blocks.min(u16::MAX as u32) as u16, 1))
            .collect();
        return (l.first_tail, mips - l.first_tail, standard, u32::from(l.first_tail < mips));
    }
    let three_d = desc.dimension == RESOURCE_DIMENSION_TEXTURE3D;
    let mut standard = Vec::new();
    let mut packed_bytes = 0u64;
    for m in 0..mips {
        let w = ((desc.width >> m).max(1)) as u32;
        let h = (desc.height >> m).max(1);
        let d = if three_d { ((desc.depth_or_array_size as u32) >> m).max(1) } else { 1 };
        let fills = w >= tw && h >= th && (!three_d || d >= td);
        if fills && packed_bytes == 0 {
            standard.push((w.div_ceil(tw), h.div_ceil(th).min(u16::MAX as u32) as u16, d.div_ceil(td).min(u16::MAX as u32) as u16));
        } else {
            packed_bytes += crate::resource::subresource_info(desc, m).size_in_bytes;
        }
    }
    let n_std = standard.len() as u32;
    let packed_tiles = packed_bytes.div_ceil(65536) as u32;
    (n_std, mips - n_std, standard, packed_tiles)
}

/// `false` with `HAMLET_XG_GFX10_TILES=0`: the old byte-count packed-tile rule (A/B check).
fn gfx10_tile_counts_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_XG_GFX10_TILES").map_or(true, |v| v != "0"))
}

/// `false` with `HAMLET_DS_CHUNK_CACHE=0`: overflowing reads fail as before (A/B check).
fn chunk_cache_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_DS_CHUNK_CACHE").map_or(true, |v| v != "0"))
}

/// GFX10 layout of one slice of a 64 KiB-swizzled 2D texture (`None` for other layouts,
/// dimensions or element sizes). Every 64 KiB 2D mode has the same block dimensions per
/// element size, so the `SW_64KB_D` equation sizes them all.
pub fn gfx10_slice_layout(desc: &ResourceDesc) -> Option<crate::gfx10_tiling::SliceLayout> {
    if desc.dimension != RESOURCE_DIMENSION_TEXTURE2D || !is_64kb_tiled_layout(desc.layout) || desc.sample_desc.count > 1 {
        return None;
    }
    let (bpe, block) = crate::resource::format_block_info(desc.format);
    let eq = crate::gfx10_tiling::equation(crate::gfx10_tiling::SwMode::S64KD, bpe, true)?;
    let (w, h) = crate::gfx10_tiling::element_extent(desc.width, desc.height, block);
    Some(crate::gfx10_tiling::layout_2d(&eq, w, h, crate::resource::mip_count(desc).max(1)))
}

/// GFX10 64 KiB blocks in one slice of a 64 KiB-swizzled 2D texture.
pub fn gfx10_slice_tiles(desc: &ResourceDesc) -> Option<u32> {
    gfx10_slice_layout(desc).map(|l| (l.slice_bytes / crate::gfx10_tiling::BLOCK_BYTES) as u32)
}

/// Array slices that tile separately (1 for 3D textures and buffers).
fn tiling_slices(desc: &ResourceDesc) -> u32 {
    if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D || desc.dimension == RESOURCE_DIMENSION_BUFFER {
        1
    } else {
        desc.depth_or_array_size.max(1) as u32
    }
}

/// `true` for `XG_TEXTURE_LAYOUT` values with 64 KiB swizzle blocks (`0x100 | mode`, modes
/// `64KB_{Z,S,D,R}`, `_T` and `_X`; `xg_xs.h` enum values).
pub fn is_64kb_tiled_layout(layout: u32) -> bool {
    layout & !0x1F == 0x100 && matches!(layout & 0x1F, 0x08..=0x0B | 0x10..=0x13 | 0x18..=0x1B)
}

/// Tile placement of a tiled texture, the console order: slice-major, and inside each slice
/// the packed tail first, then the standard mips from the smallest to mip 0
/// (`[tail][mip n_std-1] ... [mip 0]`, the GFX10 surface order of `gfx10_tiling`).
///
/// From the title's code (`m6_assert_and_watchdog_spec.md` 1.4 / 1.6 A): its stream-record
/// builder takes each standard mip's `StartTileIndexInOverallResource` from this call but
/// hard-codes the packed level's start to tile 0 and its size to `tiles_per_slice - sum(std)`,
/// and its files store each level of every slice back to back from the smallest level. Measured
/// with the old mip-0-first numbering (phase 2G `g0`, BC7 512x512x32 at `0x10A`): mip 1's
/// one-tile per-slice reads landed inside the file's four-tile mip 0 blocks (the `0x4ffd868` /
/// `0x4ffd879` per-slice asserts). `HAMLET_XG_TILE_ORDER=mip0` restores the old mip-0-first
/// order and `=mip` the old mip-major order (diagnosis only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileLayout {
    pub n_std: u32,
    pub n_packed: u32,
    /// Tiles of each standard mip in one slice, `(w, h, d)`.
    pub standard: Vec<(u32, u16, u16)>,
    /// Packed-tail tiles of one slice.
    pub packed_tiles: u32,
    pub slices: u32,
}

impl TileLayout {
    pub fn of(desc: &ResourceDesc) -> Self {
        let (n_std, n_packed, standard, packed_tiles) = tiling_per_slice(desc);
        Self { n_std, n_packed, standard, packed_tiles, slices: tiling_slices(desc) }
    }

    fn mip_tiles(&self, mip: usize) -> u32 {
        self.standard.get(mip).map_or(0, |&(w, h, d)| w * h as u32 * d as u32)
    }

    pub fn per_slice(&self) -> u32 {
        (0..self.standard.len()).map(|m| self.mip_tiles(m)).sum::<u32>() + self.packed_tiles
    }

    pub fn total_tiles(&self) -> u32 {
        self.per_slice().saturating_mul(self.slices)
    }

    /// First tile of standard mip `mip` in `slice`.
    pub fn standard_start(&self, mip: u32, slice: u32) -> u32 {
        match tile_order() {
            TileOrder::MipMajor => {
                let before: u32 = (0..mip as usize).map(|m| self.mip_tiles(m)).sum();
                before * self.slices + slice * self.mip_tiles(mip as usize)
            }
            TileOrder::Mip0First => slice * self.per_slice() + (0..mip as usize).map(|m| self.mip_tiles(m)).sum::<u32>(),
            TileOrder::TailFirst => {
                let smaller: u32 = (mip as usize + 1..self.standard.len()).map(|m| self.mip_tiles(m)).sum();
                slice * self.per_slice() + self.packed_tiles + smaller
            }
        }
    }

    /// First tile of `slice`'s packed tail.
    pub fn packed_start(&self, slice: u32) -> u32 {
        match tile_order() {
            TileOrder::MipMajor => self.standard_start(self.n_std, 0) + slice * self.packed_tiles,
            TileOrder::Mip0First => self.standard_start(self.n_std, slice),
            TileOrder::TailFirst => slice * self.per_slice(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileOrder {
    TailFirst,
    Mip0First,
    MipMajor,
}

/// Diagnosis switch `HAMLET_XG_TILE_ORDER` = `mip0` | `mip` (see [`TileLayout`]).
fn tile_order() -> TileOrder {
    static V: OnceLock<TileOrder> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("HAMLET_XG_TILE_ORDER").as_deref() {
        Ok("mip") => TileOrder::MipMajor,
        Ok("mip0") => TileOrder::Mip0First,
        _ => TileOrder::TailFirst,
    })
}

/// Bytes a 64 KiB-tiled texture occupies (whole tiles), `None` for other layouts. The title
/// sizes and places such resources with `GetResourceAllocationInfo` and then writes each
/// subresource at its tile offset (measured: a BC7 512x512x32 array at `0x10A` needs 192 tiles,
/// 0xC00000 bytes, where the linear footprint is 0xAD0000).
pub fn tiled_allocation_bytes(desc: &ResourceDesc) -> Option<u64> {
    // D3D12_RESOURCE_DIMENSION_TEXTURE1D = 2.
    let texture = matches!(desc.dimension, 2 | RESOURCE_DIMENSION_TEXTURE2D | RESOURCE_DIMENSION_TEXTURE3D);
    (texture && desc.sample_desc.count <= 1 && is_64kb_tiled_layout(desc.layout))
        .then(|| TileLayout::of(desc).total_tiles() as u64 * 65536)
}

/// 10 — `GetResourceTiling(pNumTilesForEntireResource, pPackedMipDesc,
/// pStandardTileShapeForNonPackedMips, pNumSubresourceTilings, FirstSubresourceTilingToGet,
/// pSubresourceTilingsForNonPackedMips)`: the public `ID3D12Device::GetResourceTiling`
/// contract without the resource argument (the computer's desc is the resource). The
/// argument order is that contract's; it is not verified against the title's call sites.
/// Every output is optional; 12-byte packed-mip / tile-shape / subresource-tiling structs.
unsafe extern "system" fn xg_get_resource_tiling(
    this: *mut c_void,
    num_tiles: *mut u32,
    packed_mip: *mut u8,
    tile_shape: *mut u32,
    num_sub_tilings: *mut u32,
    first_sub: u32,
    sub_tilings: *mut u8,
) -> HResult {
    unsafe { rec(this, "GetResourceTiling") };
    let ServiceState::XgComputer { desc } = (unsafe { svc(this) }) else {
        return E_FAIL;
    };
    let tl = TileLayout::of(desc);
    let (n_std, n_packed, packed_tiles, slices) = (tl.n_std, tl.n_packed, tl.packed_tiles, tl.slices);
    let per_slice: u32 = tl.per_slice();
    diag_log(|| {
        format!(
            "xg tiling {} std_mips={n_std} packed_mips={n_packed} packed_tiles={packed_tiles} per_slice={per_slice} first_sub={first_sub} out=[{},{},{},{},{}]",
            desc_text(desc),
            !num_tiles.is_null(),
            !packed_mip.is_null(),
            !tile_shape.is_null(),
            !num_sub_tilings.is_null(),
            !sub_tilings.is_null()
        )
    });
    static SITE: AtomicUsize = AtomicUsize::new(0);
    ds_event(&SITE, 200, || {
        (
            format!(
                "XG GetResourceTiling format={} {}x{}x{} mips={} std_mips={n_std} packed_mips={n_packed} packed_tiles={packed_tiles} tiles_per_slice={per_slice} first_sub={first_sub}",
                desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels
            ),
            None,
        )
    });
    unsafe {
        if proxy::plausible_ptr(num_tiles) {
            *num_tiles = tl.total_tiles();
        }
        if proxy::plausible_ptr(packed_mip) {
            packed_mip.write(n_std.min(255) as u8);
            packed_mip.add(1).write(n_packed.min(255) as u8);
            (packed_mip.add(4) as *mut u32).write_unaligned(packed_tiles);
            (packed_mip.add(8) as *mut u32).write_unaligned(if n_packed > 0 { tl.packed_start(0) } else { 0 });
        }
        if proxy::plausible_ptr(tile_shape) {
            let (w, h, d) = standard_tile_shape(desc);
            for (i, v) in [w, h, d].into_iter().enumerate() {
                tile_shape.add(i).write_unaligned(v);
            }
        }
        if proxy::plausible_ptr(num_sub_tilings) {
            let mips = n_std + n_packed;
            let total = mips * slices;
            let want = (*num_sub_tilings).min(total.saturating_sub(first_sub));
            *num_sub_tilings = want;
            if proxy::plausible_ptr(sub_tilings) {
                for i in 0..want {
                    let sub = first_sub + i;
                    let (mip, slice) = (sub % mips.max(1), sub / mips.max(1));
                    let rec = sub_tilings.add(i as usize * 12);
                    if let Some(&(w, h, d)) = tl.standard.get(mip as usize) {
                        (rec as *mut u32).write_unaligned(w);
                        (rec.add(4) as *mut u16).write_unaligned(h);
                        (rec.add(6) as *mut u16).write_unaligned(d);
                        (rec.add(8) as *mut u32).write_unaligned(tl.standard_start(mip, slice));
                    } else {
                        // Packed mip: D3D12_PACKED_TILE.
                        std::ptr::write_bytes(rec, 0, 8);
                        (rec.add(8) as *mut u32).write_unaligned(u32::MAX);
                    }
                }
            }
        }
    }
    S_OK
}

/// Verified Xbox `XGTextureAddressComputer`: does NOT inherit `IUnknown`!
/// Slot 0 = `AddRef`, 1 = `Release`, 2 = `GetResourceLayout`, 3 = `GetResourceSizeBytes`,
/// 4 = `GetResourceBaseAlignmentBytes`, 5 = `GetMipLevelOffsetBytes`, 8 = `CopyIntoSubresource`.
pub static XG_VTBL: RawVtbl<24> = {
    let mut t = fallback_slots!(xg_unimpl_slot, 24);
    t[0] = proxy::proxy_add_ref as *const ();
    t[1] = proxy::proxy_release as *const ();
    t[2] = xg_get_resource_layout as *const ();
    t[3] = xg_get_resource_size_bytes as *const ();
    t[4] = xg_get_resource_base_alignment_bytes as *const ();
    t[5] = xg_get_mip_level_offset_bytes as *const ();
    t[6] = xg_get_texel_element_offset_bytes as *const ();
    t[8] = xg_copy_into_subresource as *const ();
    t[9] = xg_copy_from_subresource as *const ();
    t[10] = xg_get_resource_tiling as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IDStorageFactoryX (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(ds_factory_unimpl_slot, ds_factory_named_slot, iface::DSTORAGE_FACTORY);

unsafe extern "system" fn dsf_create_queue(
    this: *mut c_void,
    _desc: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateQueue") };
    let rt = unsafe { rt(this) };
    let q = rt.new_service(
        iface::DSTORAGE_QUEUE,
        "IDStorageQueueX",
        DS_QUEUE_VTBL.as_ptr(),
        ServiceState::DsQueue {
            pending: Mutex::new(Vec::new()),
            exec_lock: Mutex::new(()),
            failed_since_status: AtomicI32::new(S_OK),
            requests_total: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            submits: AtomicU64::new(0),
            error_event: Mutex::new(None),
        },
    );
    unsafe { proxy::hand_out(q, ppv) }
}

unsafe extern "system" fn dsf_open_file(
    this: *mut c_void,
    path: *const u16,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "OpenFile") };
    let Some(p) = (unsafe { proxy::wide_to_string(path) }) else {
        unsafe { proxy::null_out(ppv) };
        return E_INVALIDARG;
    };
    let rt = unsafe { rt(this) };
    let host_path = remap_dstorage_path(&p);
    let host = host_path.to_string_lossy().into_owned();
    static OPEN_EVENTS: AtomicUsize = AtomicUsize::new(0);
    let r = match File::open(&host_path) {
        Ok(f) => {
            let size = f.metadata().map(|m| m.len()).unwrap_or(0);
            #[cfg(windows)]
            let overlapped = open_overlapped_file(&host_path);
            let proxy = rt.new_service(
                iface::DSTORAGE_FILE,
                "IDStorageFileX",
                DS_FILE_VTBL.as_ptr(),
                ServiceState::DsFile {
                    path: host.clone(),
                    size,
                    file: RwLock::new(Some(f)),
                    #[cfg(windows)]
                    overlapped: RwLock::new(overlapped),
                },
            );
            ds_event(&OPEN_EVENTS, 256, || (format!("ds OpenFile file={proxy:p} size={size:#x}"), Some(host)));
            Ok(proxy)
        }
        Err(_) => {
            unsafe { rec(this, "OpenFile(not-found)") };
            ds_event(&OPEN_EVENTS, 256, || ("ds OpenFile(not-found)".to_string(), Some(host)));
            Err(E_FILE_NOT_FOUND)
        }
    };
    unsafe { finish(r, ppv) }
}

unsafe extern "system" fn dsf_create_status_array(
    this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateStatusArray") };
    if capacity == 0 || capacity > 1 << 20 {
        unsafe { proxy::null_out(ppv) };
        return E_INVALIDARG;
    }
    let entries = (0..capacity).map(|_| DsStatusEntry { complete: AtomicBool::new(false), hr: AtomicI32::new(S_OK) }).collect();
    let a = unsafe { rt(this) }.new_service(
        iface::DSTORAGE_STATUS_ARRAY,
        "IDStorageStatusArrayX",
        DS_STATUS_VTBL.as_ptr(),
        ServiceState::DsStatusArray { entries },
    );
    unsafe { proxy::hand_out(a, ppv) }
}

unsafe extern "system" fn dsf_set_debug_flags(this: *mut c_void, flags: u32) {
    unsafe {
        rec(this, "SetDebugFlags");
        if let ServiceState::DsFactory { debug_flags, .. } = svc(this) {
            debug_flags.store(flags, Ordering::Relaxed);
        }
    }
}

unsafe extern "system" fn dsf_set_staging_buffer_size(this: *mut c_void, size: u32) -> HResult {
    unsafe {
        rec(this, "SetStagingBufferSize");
        if let ServiceState::DsFactory { staging_buffer_size, .. } = svc(this) {
            staging_buffer_size.store(size, Ordering::Relaxed);
        }
    }
    S_OK
}

unsafe extern "system" fn dsf_get_stats(this: *mut c_void, out_stats: *mut u8) {
    unsafe { rec(this, "GetStats") };
    if proxy::plausible_ptr(out_stats) {
        unsafe { std::ptr::write_bytes(out_stats, 0, 256) };
    }
}

pub static DS_FACTORY_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(ds_factory_unimpl_slot, 17);
    proxy::fill_unknown(&mut t);
    t[3] = dsf_create_queue as *const ();
    t[4] = dsf_open_file as *const ();
    t[5] = dsf_create_status_array as *const ();
    t[6] = ds_factory_named_slot::<6> as *const (); // SetCpuAffinity (Xbox slot 6)
    t[7] = dsf_set_debug_flags as *const ();
    t[8] = dsf_set_staging_buffer_size as *const ();
    t[9] = dsf_get_stats as *const ();              // IDStorageFactoryX1::GetStats (Xbox slot 9)
    t[10] = dsf_create_queue as *const ();          // IDStorageFactoryX1::CreateQueue1 (Xbox slot 10)
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IDStorageQueueX (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(ds_queue_unimpl_slot, ds_queue_named_slot, iface::DSTORAGE_QUEUE);

#[derive(Clone, Copy)]
struct QueueParts<'a> {
    pending: &'a Mutex<Vec<DsPending>>,
    exec_lock: &'a Mutex<()>,
    failed_since_status: &'a AtomicI32,
    requests_total: &'a AtomicU64,
    requests_failed: &'a AtomicU64,
    submits: &'a AtomicU64,
    error_event: &'a Mutex<Option<OwnedEvent>>,
}

unsafe fn queue_parts<'a>(this: *mut c_void) -> Option<QueueParts<'a>> {
    match unsafe { svc(this) } {
        ServiceState::DsQueue { pending, exec_lock, failed_since_status, requests_total, requests_failed, submits, error_event } => {
            Some(QueueParts { pending, exec_lock, failed_since_status, requests_total, requests_failed, submits, error_event })
        }
        _ => None,
    }
}

/// `true` if a page array starting at `array` can hold the handles a `len`-byte span starting
/// `offset` bytes into its first page needs.
fn page_array_plausible(array: usize, offset: usize, len: usize) -> bool {
    let pages = (offset + len).div_ceil(PHYSICAL_PAGE_BYTES).max(1);
    let last = array.checked_add((pages - 1) * 8);
    proxy::plausible_ptr(array as *const u8) && last.is_some_and(|l| proxy::plausible_ptr(l as *const u8))
}

/// Validate a title request and snapshot what `Submit` needs. Returns the snapshot and a
/// telemetry tag. A file-sourced snapshot holds one reference on the file proxy.
///
/// # Safety
/// `this` must be a live queue proxy.
unsafe fn snapshot_request(this: *mut c_void, req: *const DsRequestRaw) -> (DsRequest, String) {
    let fail = |hr, tag: &str| (DsRequest::Failed { hr }, tag.to_string());
    if !proxy::plausible_ptr(req) {
        return fail(E_INVALIDARG, "EnqueueRequest(bad-request-ptr)");
    }
    let r = unsafe { req.read_unaligned() };
    let o = DsRequestOptions::decode(r.options);
    if o.swizzle_mode != 0 {
        return fail(E_NOTIMPL, "EnqueueRequest(unsupported-swizzle)");
    }
    let pages_needed = o.destination_is_physical_pages || o.source_is_physical_pages;
    if pages_needed && physical_page_accessor().is_none() {
        return fail(E_NOTIMPL, "EnqueueRequest(unsupported-physical-pages)");
    }
    if r.destination_size == 0 || r.destination_size > DS_MAX_REQUEST_BYTES {
        return fail(E_INVALIDARG, "EnqueueRequest(bad-destination)");
    }
    let dst = if o.destination_is_physical_pages {
        let (array, offset) = (r.destination as usize, (r.destination_page_offset & 0xFFFF) as usize);
        if !page_array_plausible(array, offset, r.destination_size as usize) {
            return fail(E_INVALIDARG, "EnqueueRequest(bad-destination)");
        }
        DsDestination::Pages { array, offset }
    } else {
        let p = r.destination as usize;
        if !proxy::plausible_ptr(p as *const u8) {
            return fail(E_INVALIDARG, "EnqueueRequest(bad-destination)");
        }
        DsDestination::Memory(p)
    };
    let transform = if o.bcpack_mode != 0 {
        DsTransform::BcPack { mode: o.bcpack_mode }
    } else if o.zlib {
        DsTransform::Zlib
    } else {
        DsTransform::Copy
    };
    if r.source_size > DS_MAX_REQUEST_BYTES || (transform == DsTransform::Copy && r.source_size > r.destination_size) {
        return fail(E_INVALIDARG, "EnqueueRequest(bad-size)");
    }
    let size = r.source_size;
    let (src, src_tag) = if o.source_is_physical_pages {
        let (array, offset) = (r.source as usize, (r.file_offset & 0xFFFF) as usize);
        if size > 0 && !page_array_plausible(array, offset, size as usize) {
            return fail(E_INVALIDARG, "EnqueueRequest(bad-source)");
        }
        (DsSource::Pages { array, offset }, "physical-pages")
    } else if o.source_is_memory {
        let p = r.source as usize;
        if size > 0 && !proxy::plausible_ptr(p as *const u8) {
            return fail(E_INVALIDARG, "EnqueueRequest(bad-source)");
        }
        (DsSource::Memory(p), "memory")
    } else {
        let file = r.source as usize as *mut c_void;
        if unsafe { rt(this) }.proxy_of(file, iface::DSTORAGE_FILE).is_none() {
            return fail(E_INVALIDARG, "EnqueueRequest(foreign-file)");
        }
        unsafe { proxy::com_add_ref(file) };
        (DsSource::File { file: file as usize, offset: r.file_offset }, "file")
    };
    let transform_tag = match transform {
        DsTransform::Copy => String::new(),
        DsTransform::Zlib => "-zlib".to_string(),
        DsTransform::BcPack { mode } => format!("-bcpack{mode}"),
    };
    let dst_tag = if matches!(dst, DsDestination::Pages { .. }) { "->physical-pages" } else { "" };
    let tag = format!("EnqueueRequest({src_tag}{transform_tag}{dst_tag})");
    // Opt-in (`HAMLET_DS_PAGE_SNAPSHOT=1`): copy the page arrays now. Off by default: measured
    // in m6 phase 2C, the title fills page arrays after `EnqueueRequest` and before `Submit`
    // (64 requests saw page 0 at enqueue time), so they are read at `Submit`.
    let mut page_lists = Vec::new();
    let (mut src, mut dst) = (src, dst);
    if page_snapshot_enabled() {
        let mut snap = |array: &mut usize, offset: usize, len: usize| {
            let n = (offset + len).div_ceil(PHYSICAL_PAGE_BYTES).max(1);
            if let Some(b) = sys::try_read(*array, n * 8) {
                let v: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                *array = v.as_ptr() as usize;
                page_lists.push(v);
            }
        };
        if let DsDestination::Pages { array, offset } = &mut dst {
            let len = if transform == DsTransform::Copy { size } else { r.destination_size } as usize;
            snap(array, *offset, len);
        }
        if let DsSource::Pages { array, offset } = &mut src {
            snap(array, *offset, size as usize);
        }
    }
    (DsRequest::Transfer { src, size, dst, dst_size: r.destination_size, transform, options: r.options, page_lists }, tag)
}

/// `true` with `HAMLET_DS_PAGE_SNAPSHOT=1` (page arrays copied at enqueue; diagnosis only).
fn page_snapshot_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_DS_PAGE_SNAPSHOT").is_ok_and(|v| v == "1"))
}

/// `true` if `s` starts with a zlib (RFC 1950) header rather than a raw deflate block.
fn has_zlib_header(s: &[u8]) -> bool {
    s.len() >= 2 && s[0] & 0x0F == 8 && s[0] >> 4 <= 7 && ((s[0] as u16) << 8 | s[1] as u16).is_multiple_of(31)
}

/// Outcome of one inflate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inflated {
    /// Bytes written. Less than the destination when the stream ended early.
    pub len: usize,
    /// The stream looked zlib-wrapped but only decoded as raw deflate.
    pub raw_fallback: bool,
}

/// Inflate `src` (zlib-wrapped or raw deflate) into `dst`. A stream whose first two bytes happen
/// to look like a zlib header but that fails to decode as zlib is retried as raw deflate.
pub fn inflate_into(src: &[u8], dst: &mut [u8]) -> Result<Inflated, HResult> {
    fn drain<R: Read>(mut r: R, dst: &mut [u8]) -> Result<usize, HResult> {
        let map = |e: std::io::Error| match e.kind() {
            std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput | std::io::ErrorKind::UnexpectedEof => {
                DS_E_INVALID_DATA
            }
            _ => io_hresult(&e),
        };
        let mut n = 0;
        while n < dst.len() {
            match r.read(&mut dst[n..]).map_err(map)? {
                0 => return Ok(n),
                k => n += k,
            }
        }
        let mut probe = [0u8; 1];
        match r.read(&mut probe).map_err(map)? {
            0 => Ok(n),
            _ => Err(DS_E_INSUFFICIENT_BUFFER),
        }
    }
    if has_zlib_header(src) {
        match drain(flate2::read::ZlibDecoder::new(src), dst) {
            Err(DS_E_INVALID_DATA) => {
                drain(flate2::read::DeflateDecoder::new(src), dst).map(|len| Inflated { len, raw_fallback: true })
            }
            r => r.map(|len| Inflated { len, raw_fallback: false }),
        }
    } else {
        drain(flate2::read::DeflateDecoder::new(src), dst).map(|len| Inflated { len, raw_fallback: false })
    }
}

/// Walk a `len`-byte span of physical pages that starts `offset` bytes into the first page of
/// `array`, calling `f(page_handle, offset_in_page, range_in_span)` per page piece.
///
/// # Safety
/// `array` must hold one readable `u64` per page the span touches.
unsafe fn for_each_page_piece(
    array: usize,
    offset: usize,
    len: usize,
    mut f: impl FnMut(u64, usize, std::ops::Range<usize>) -> bool,
) -> Result<(), HResult> {
    let (mut done, mut k, mut off) = (0usize, 0usize, offset);
    while done < len {
        let page = unsafe { (array as *const u64).add(k).read_unaligned() };
        let n = (PHYSICAL_PAGE_BYTES - off).min(len - done);
        if !f(page, off, done..done + n) {
            return Err(DS_E_UNKNOWN_PHYSICAL_PAGE);
        }
        done += n;
        k += 1;
        off = 0;
    }
    Ok(())
}

/// `HRESULT_FROM_WIN32(ERROR_INVALID_ADDRESS)`: a page handle the memory layer does not know.
pub const DS_E_UNKNOWN_PHYSICAL_PAGE: HResult = hresult_from_win32(487);

#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: *mut c_void,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn ReadFile(
        file: *mut c_void,
        buf: *mut c_void,
        bytes_to_read: u32,
        bytes_read: *mut u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn GetOverlappedResult(
        file: *mut c_void,
        overlapped: *const Overlapped,
        bytes_transferred: *mut u32,
        wait: i32,
    ) -> i32;
    fn ResetEvent(h: *mut c_void) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(windows)]
fn open_overlapped_file(path: &std::path::Path) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
        .ok()
}

#[cfg(windows)]
thread_local! {
    static DS_IO_EVENT: OwnedEvent = OwnedEvent(sys::create_event(true) as usize);
}

#[cfg(windows)]
fn read_overlapped_exact(f: &File, offset: u64, out: &mut [u8]) -> Result<(), HResult> {
    use std::os::windows::io::AsRawHandle;
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_NOACCESS: u32 = 998;
    const ERROR_HANDLE_EOF: u32 = 38;
    const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
    let raw = f.as_raw_handle();
    let h_event = DS_IO_EVENT.with(|e| e.0 as *mut c_void);
    if h_event.is_null() {
        return Err(hresult_from_win32(ERROR_NOT_ENOUGH_MEMORY));
    }
    let mut pos = 0usize;
    while pos < out.len() {
        let cur_off = offset.saturating_add(pos as u64);
        let chunk = (out.len() - pos).min(0x4000_0000) as u32;
        unsafe { ResetEvent(h_event) };
        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: cur_off as u32,
            offset_high: (cur_off >> 32) as u32,
            h_event,
        };
        let ok = unsafe {
            ReadFile(
                raw,
                out[pos..].as_mut_ptr().cast::<c_void>(),
                chunk,
                std::ptr::null_mut(),
                &mut ov,
            )
        };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            if err == ERROR_HANDLE_EOF {
                return Err(io_hresult(&std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short overlapped read",
                )));
            }
            if err == ERROR_NOACCESS {
                eprintln!(
                    "[hamlet-d3d12x] ERROR: read_overlapped_exact ReadFile ERROR_NOACCESS dst={:#p} chunk={chunk} off={cur_off:#x}",
                    out[pos..].as_mut_ptr()
                );
            }
            if err != ERROR_IO_PENDING {
                return Err(hresult_from_win32(err));
            }
        }
        let mut got = 0u32;
        let ok2 = unsafe { GetOverlappedResult(raw, &ov, &mut got, 1) };
        if ok2 == 0 {
            let err2 = unsafe { GetLastError() };
            if err2 == ERROR_HANDLE_EOF {
                return Err(io_hresult(&std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short overlapped read",
                )));
            }
            if err2 == ERROR_NOACCESS {
                eprintln!(
                    "[hamlet-d3d12x] ERROR: read_overlapped_exact GetOverlappedResult ERROR_NOACCESS dst={:#p} chunk={chunk} off={cur_off:#x}",
                    out[pos..].as_mut_ptr()
                );
            }
            return Err(hresult_from_win32(err2));
        }
        if got == 0 {
            return Err(io_hresult(&std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short overlapped read",
            )));
        }
        pos += got as usize;
    }
    Ok(())
}

/// Read `out.len()` bytes at `offset` of a file proxy.
fn read_file(rt: &D3D12XRuntime, file: usize, offset: u64, out: &mut [u8]) -> Result<(), HResult> {
    let Some(ProxyState::Service(ServiceState::DsFile {
        file: handle,
        #[cfg(windows)]
        overlapped,
        ..
    })) = rt.proxy_of(file as *mut c_void, iface::DSTORAGE_FILE).map(|o| &o.state)
    else {
        return Err(E_INVALIDARG);
    };
    #[cfg(windows)]
    {
        let io_guard = crate::mirror_sync::begin_kernel_write_target(out.as_mut_ptr() as usize, out.len());
        let res = {
            let ov_res = {
                let ov_guard = overlapped.read().unwrap();
                ov_guard.as_ref().map(|ov_file| read_overlapped_exact(ov_file, offset, out))
            };
            if let Some(r) = ov_res {
                r
            } else {
                use std::os::windows::fs::FileExt;
                let guard = handle.read().unwrap();
                let Some(f) = guard.as_ref() else {
                    io_guard.finish(0);
                    return Err(DS_E_FILE_CLOSED);
                };
                let mut pos = 0usize;
                let mut seek_res = Ok(());
                while pos < out.len() {
                    match f.seek_read(&mut out[pos..], offset.saturating_add(pos as u64)) {
                        Ok(0) => {
                            seek_res = Err(io_hresult(&std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "short read",
                            )));
                            break;
                        }
                        Ok(n) => pos += n,
                        Err(e) => {
                            seek_res = Err(io_hresult(&e));
                            break;
                        }
                    }
                }
                seek_res
            }
        };
        io_guard.finish(if res.is_ok() { out.len() } else { 0 });
        res
    }
    #[cfg(not(windows))]
    {
        use std::io::{Seek, SeekFrom};
        let mut guard = handle.write().unwrap();
        let Some(f) = guard.as_mut() else { return Err(DS_E_FILE_CLOSED) };
        f.seek(SeekFrom::Start(offset)).map_err(|e| io_hresult(&e))?;
        f.read_exact(out).map_err(|e| io_hresult(&e))
    }
}

/// Copy `size` bytes of a source into `out` (exactly `size` long).
///
/// # Safety
/// A memory source must be readable for `out.len()` bytes and must not overlap `out`.
unsafe fn read_source(rt: &D3D12XRuntime, src: DsSource, out: &mut [u8]) -> Result<(), HResult> {
    match src {
        DsSource::File { file, offset } => read_file(rt, file, offset, out),
        DsSource::Memory(p) => {
            unsafe { std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), out.len()) };
            Ok(())
        }
        DsSource::Pages { array, offset } => {
            let acc = physical_page_accessor().ok_or(E_NOTIMPL)?;
            unsafe { for_each_page_piece(array, offset, out.len(), |page, off, range| (acc.read)(page, off, &mut out[range])) }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Whole-chunk decompression cache and BCPack neutral fill (milestone 6 phase 2C)
// ---------------------------------------------------------------------------------------------
//
// The title's request builder reads one array slice per request out of compressed chunks that
// hold several slices: every request names the whole compressed chunk (`source_size`) but a
// `file_offset` of `chunk_start + d` and a `destination_size` of one slice
// (`m6_p2c_prep_tiling_and_ui.md` 1.1). This is a Hamlet-side workaround, not console
// behaviour: the first request of a chunk (d = 0) inflates the whole chunk, delivers its first
// `destination_size` bytes and keeps the output; later requests with the same file and
// `source_size` and an offset inside the kept output are served `[d, d + destination_size)`.

/// Bytes of decompressed chunks kept at most.
const CHUNK_CACHE_CAP: usize = 64 << 20;
/// Largest whole-chunk output inflated for the cache.
const CHUNK_MAX_OUT: usize = 16 << 20;

struct ChunkEntry {
    file: usize,
    size: u32,
    cfo: u64,
    data: Vec<u8>,
    tick: u64,
}

#[derive(Default)]
struct ChunkCache {
    entries: Vec<ChunkEntry>,
    bytes: usize,
    tick: u64,
    /// Active `(file, size)` chunk keys pinned by in-flight parallel DirectStorage batches so
    /// concurrent chains cannot evict each other's head chunk before later slices read it.
    pinned: Vec<((usize, u32), usize)>,
}

impl ChunkCache {
    fn is_pinned(&self, file: usize, size: u32) -> bool {
        self.pinned.iter().any(|&(k, n)| k == (file, size) && n > 0)
    }

    fn trim_unpinned(&mut self) {
        while self.bytes > CHUNK_CACHE_CAP && self.entries.len() > 1 {
            let Some((i, _)) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !self.is_pinned(e.file, e.size))
                .min_by_key(|(_, e)| e.tick)
            else {
                break;
            };
            let old = self.entries.swap_remove(i);
            self.bytes -= old.data.len();
        }
    }
}

static CHUNK_CACHE: Mutex<ChunkCache> = Mutex::new(ChunkCache { entries: Vec::new(), bytes: 0, tick: 0, pinned: Vec::new() });

/// RAII guard pinning `(file, size)` chunk-cache keys for the duration of a parallel DS batch.
struct ChunkPinGuard {
    keys: Vec<(usize, u32)>,
}

impl ChunkPinGuard {
    fn new(keys: Vec<(usize, u32)>) -> Self {
        if !keys.is_empty() {
            let mut c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
            for &k in &keys {
                if let Some(entry) = c.pinned.iter_mut().find(|(ek, _)| *ek == k) {
                    entry.1 += 1;
                } else {
                    c.pinned.push((k, 1));
                }
            }
        }
        Self { keys }
    }
}

impl Drop for ChunkPinGuard {
    fn drop(&mut self) {
        if !self.keys.is_empty() {
            let mut c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
            for &k in &self.keys {
                if let Some(pos) = c.pinned.iter().position(|(ek, _)| *ek == k) {
                    if c.pinned[pos].1 <= 1 {
                        c.pinned.swap_remove(pos);
                    } else {
                        c.pinned[pos].1 -= 1;
                    }
                }
            }
            c.trim_unpinned();
        }
    }
}
static CC_FILLS: AtomicU64 = AtomicU64::new(0);
static CC_HITS: AtomicU64 = AtomicU64::new(0);
static CC_MISSES: AtomicU64 = AtomicU64::new(0);
static CC_CLIPS_REFUSED: AtomicU64 = AtomicU64::new(0);
static BCPACK_FILLS: AtomicU64 = AtomicU64::new(0);
static BCPACK_DECODED: AtomicU64 = AtomicU64::new(0);

/// Chunk-cache and BCPack-fill totals for the report.
#[derive(Debug, Clone, Copy, Default)]
pub struct DsCacheStats {
    pub fills: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
    pub bcpack_fills: u64,
    /// BCPack requests decoded by the user-supplied decoder (`HAMLET_BCPACK_DLL`).
    pub bcpack_decoded: u64,
    /// Overflowing non-tile-shaped reads left failing.
    pub clips_refused: u64,
}

pub fn ds_cache_stats() -> DsCacheStats {
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    DsCacheStats {
        fills: ld(&CC_FILLS),
        hits: ld(&CC_HITS),
        misses: ld(&CC_MISSES),
        bytes: CHUNK_CACHE.lock().map(|c| c.bytes as u64).unwrap_or(0),
        bcpack_fills: ld(&BCPACK_FILLS),
        bcpack_decoded: ld(&BCPACK_DECODED),
        clips_refused: ld(&CC_CLIPS_REFUSED),
    }
}

/// Serve `out` from a kept chunk of `file` with compressed size `size` that covers `offset`.
pub(crate) fn chunk_cache_lookup(file: usize, size: u32, offset: u64, out: &mut [u8]) -> Option<usize> {
    let mut c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    c.tick += 1;
    let tick = c.tick;
    let e = c.entries.iter_mut().find(|e| {
        e.file == file && e.size == size && offset >= e.cfo && offset - e.cfo < e.data.len() as u64 && (offset - e.cfo) % 0x1000 == 0
    })?;
    e.tick = tick;
    let d = (offset - e.cfo) as usize;
    let n = out.len().min(e.data.len() - d);
    out[..n].copy_from_slice(&e.data[d..d + n]);
    Some(n)
}

pub(crate) fn chunk_cache_insert(file: usize, size: u32, cfo: u64, data: Vec<u8>) {
    let mut c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    c.tick += 1;
    let tick = c.tick;
    if let Some(i) = c.entries.iter().position(|e| e.file == file && e.size == size && e.cfo == cfo) {
        let old = c.entries.swap_remove(i);
        c.bytes -= old.data.len();
    }
    c.bytes += data.len();
    c.entries.push(ChunkEntry { file, size, cfo, data, tick });
    c.trim_unpinned();
}

/// Forget every kept chunk of a closed or destroyed file proxy.
pub(crate) fn chunk_cache_forget(file: usize) {
    let mut c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    let before = c.entries.len();
    c.entries.retain(|e| e.file != file);
    if c.entries.len() != before {
        c.bytes = c.entries.iter().map(|e| e.data.len()).sum();
    }
}

/// Inflate the whole of `src` (zlib or raw deflate) into a new buffer of at most `cap` bytes.
pub fn inflate_all(src: &[u8], cap: usize) -> Result<Vec<u8>, HResult> {
    fn run<R: Read>(r: R, cap: usize) -> Result<Vec<u8>, HResult> {
        let mut v = Vec::new();
        match r.take(cap as u64 + 1).read_to_end(&mut v) {
            Ok(_) if v.len() > cap => Err(DS_E_INSUFFICIENT_BUFFER),
            Ok(_) => Ok(v),
            Err(_) => Err(DS_E_INVALID_DATA),
        }
    }
    if has_zlib_header(src) {
        run(flate2::read::ZlibDecoder::new(src), cap).or_else(|_| run(flate2::read::DeflateDecoder::new(src), cap))
    } else {
        run(flate2::read::DeflateDecoder::new(src), cap)
    }
}

/// One constant block of the neutral placeholder for BCPack `mode` (`DSTORAGE_BCPACK_MODE`
/// BC1..BC7 = 1..7): BC1 mid-grey opaque; BC2 / BC3 mid-grey with alpha 1; BC4 0.5; BC5
/// (0.5, 0.5) (a flat normal); BC6H zero; BC7 mode 6 mid-grey with alpha 1.
/// `HAMLET_BCPACK_FILL=zero` keeps the old zero fill.
pub fn bcpack_fill_block(mode: u8) -> Vec<u8> {
    if std::env::var("HAMLET_BCPACK_FILL").is_ok_and(|v| v == "zero") {
        return vec![0; if matches!(mode, 1 | 4) { 8 } else { 16 }];
    }
    let bc1 = [0x10u8, 0x84, 0x10, 0x84, 0, 0, 0, 0]; // RGB565 (16, 32, 16) twice, indices 0
    let bc4 = [0x80u8, 0x80, 0, 0, 0, 0, 0, 0];
    match mode {
        1 => bc1.to_vec(),
        2 => [[0xFFu8; 8], bc1].concat(),
        3 => [[0xFFu8, 0xFF, 0, 0, 0, 0, 0, 0], bc1].concat(),
        4 => bc4.to_vec(),
        5 => [bc4, bc4].concat(),
        7 => {
            // Mode 6: bit 6 set, then R0 R1 G0 G1 B0 B1 A0 A1 (7 bits each), P0, P1, indices 0.
            let mut v: u128 = 1 << 6;
            let mut pos = 7u32;
            for c in [64u128, 64, 64, 64, 64, 64, 127, 127] {
                v |= c << pos;
                pos += 7;
            }
            v |= 1 << pos; // P0
            v |= 1 << (pos + 1); // P1
            v.to_le_bytes().to_vec()
        }
        _ => vec![0; 16],
    }
}

/// `false` with `HAMLET_DS_CLIPS=0`: overflowing reads that are not tile-shaped fail, as in
/// phase 2C.
fn clips_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("HAMLET_DS_CLIPS").map_or(true, |v| v != "0"))
}

// Optional BCPack decoder (milestone 6 phase 2D). Hamlet contains no BCPack code. When the user
// sets `HAMLET_BCPACK_DLL` to a codec DLL of their own that exports
// `BCPackDecompress(bcIndex, out, outSize, packed, packedSize) -> HRESULT`, it is loaded once
// at run time and called for BCPack requests. Measured against that export: it yields any
// prefix of a stream (an `outSize` below the stream's full size decodes the head), and an
// `outSize` above the full size can read past the packed bytes, so it is never over-asked.

/// `BCPackDecompress` of the user-supplied codec DLL.
type BcPackDecompressFn = unsafe extern "C" fn(usize, *mut u8, usize, *const u8, usize) -> i32;

/// The loaded decoder. Calls are serialised by default because the external DLL's thread safety is
/// undocumented; set `HAMLET_BCPACK_PARALLEL=1` to opt into concurrent decode.
pub(crate) struct BcPackDecoder {
    decompress: BcPackDecompressFn,
    lock: Mutex<()>,
}

/// Zero bytes kept after the packed stream handed to the decoder.
const BCPACK_SLACK: usize = 4096;
/// Furthest a split read may start past its chunk's start.
const BCPACK_SPLIT_MAX: u64 = 4 << 20;

/// Parallel `BCPackDecompress` across DirectStorage worker threads (`HAMLET_BCPACK_PARALLEL=0`
/// forces serialized calls). Verified 100% byte-identical across 8 concurrent threads on all 7
/// BC1–BC7 modes (full and prefix decodes) by `bcpack_dll_parallel_8_threads_matches_single_threaded`.
fn bcpack_parallel_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_BCPACK_PARALLEL").map_or(true, |v| v != "0"))
}

impl BcPackDecoder {
    /// Load `BCPackDecompress` from the DLL at `path`. `None` if the DLL or the export is missing.
    pub(crate) fn load(path: &std::ffi::OsStr) -> Option<Self> {
        let addr = sys::load_library_symbol(path, b"BCPackDecompress\0")?;
        // SAFETY: the export has the documented five-argument C signature.
        let decompress = unsafe { std::mem::transmute::<usize, BcPackDecompressFn>(addr) };
        Some(Self { decompress, lock: Mutex::new(()) })
    }

    /// Decode the first `out.len()` bytes of the stream in `packed[..packed_len]`
    /// (`packed` carries [`BCPACK_SLACK`] spare bytes after it). `false` on a decoder error.
    fn decode(&self, mode: u8, packed: &[u8], packed_len: usize, out: &mut [u8]) -> bool {
        if !(1..=7).contains(&mode) || packed_len == 0 || packed_len > packed.len() || out.is_empty() {
            return false;
        }
        let _g = (!bcpack_parallel_enabled()).then(|| self.lock.lock().unwrap_or_else(|p| p.into_inner()));
        // SAFETY: both buffers are live for the lengths passed.
        unsafe { (self.decompress)(mode as usize, out.as_mut_ptr(), out.len(), packed.as_ptr(), packed_len) >= 0 }
    }
}

/// The decoder named by `HAMLET_BCPACK_DLL`, loaded on first use. One note says which way it went.
fn bcpack_decoder() -> Option<&'static BcPackDecoder> {
    // Unit tests hand their decoder to `bcpack_produce` themselves, so a set variable never
    // feeds a test request's made-up bytes to a real decoder.
    if cfg!(test) {
        return None;
    }
    static DEC: OnceLock<Option<BcPackDecoder>> = OnceLock::new();
    DEC.get_or_init(|| match std::env::var_os("HAMLET_BCPACK_DLL").filter(|p| !p.is_empty()) {
        None => {
            eprintln!("[hamlet-d3d12x] BCPack: HAMLET_BCPACK_DLL is not set; BCPack requests get neutral placeholder blocks");
            None
        }
        Some(path) => {
            let dec = BcPackDecoder::load(&path);
            match dec {
                Some(_) => eprintln!("[hamlet-d3d12x] BCPack: decoder loaded from HAMLET_BCPACK_DLL"),
                None => eprintln!("[hamlet-d3d12x] BCPack: HAMLET_BCPACK_DLL could not be loaded (or has no BCPackDecompress); BCPack requests get neutral placeholder blocks"),
            }
            dec
        }
    })
    .as_ref()
}

/// Start of the chunk a split BCPack read at `offset` belongs to: a kept chunk of the same file
/// and compressed size that starts a whole number of `piece`-byte pieces before it.
pub(crate) fn bcpack_chunk_start(file: usize, size: u32, offset: u64, piece: usize) -> Option<u64> {
    let c = CHUNK_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    c.entries
        .iter()
        .filter(|e| {
            e.file == file && e.size == size && offset > e.cfo && offset - e.cfo <= BCPACK_SPLIT_MAX && (offset - e.cfo) % piece.max(0x1000) as u64 == 0
        })
        .map(|e| e.cfo)
        .max()
}

/// Reusable per-thread buffers for [`bcpack_produce`] to avoid multi-MiB page-faulting
/// allocations on every BCPack request.
struct BcPackScratch {
    packed: Vec<u8>,
    all: Vec<u8>,
}

const BCPACK_SCRATCH_RETAIN_CAP: usize = 8 << 20;

thread_local! {
    static BCPACK_SCRATCH: std::cell::RefCell<BcPackScratch> =
        const { std::cell::RefCell::new(BcPackScratch { packed: Vec::new(), all: Vec::new() }) };
}

/// Decode a BCPack request into `out` with `dec`. `false` (nothing useful written) without a
/// decoder or when it fails; the caller then writes the neutral fill.
///
/// A request for the head of a chunk decodes just its own size. A split read further into a
/// chunk (the title reads one array slice per request, see the chunk cache above) decodes the
/// chunk from its start up to the end of the read, and the output is kept for the next piece.
///
/// # Safety
/// As [`read_source`].
pub(crate) unsafe fn bcpack_produce(rt: &D3D12XRuntime, dec: Option<&BcPackDecoder>, src: DsSource, size: usize, mode: u8, out: &mut [u8]) -> bool {
    let Some(dec) = dec else { return false };
    if size == 0 {
        return false;
    }
    let (chunk_src, skip) = match src {
        DsSource::File { file, offset } if chunk_cache_enabled() => {
            if chunk_cache_lookup(file, size as u32, offset, out) == Some(out.len()) {
                CC_HITS.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            match bcpack_chunk_start(file, size as u32, offset, out.len()) {
                Some(cfo) => (DsSource::File { file, offset: cfo }, (offset - cfo) as usize),
                None => (src, 0),
            }
        }
        _ => (src, 0),
    };
    let need_packed = size.saturating_add(BCPACK_SLACK);
    let need_all = skip.saturating_add(out.len());
    BCPACK_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let BcPackScratch { packed, all } = &mut *guard;
        if packed.len() < need_packed {
            packed.resize(need_packed, 0);
        }
        packed[size..need_packed].fill(0);
        if unsafe { read_source(rt, chunk_src, &mut packed[..size]) }.is_err() {
            return false;
        }
        if all.len() < need_all {
            all.resize(need_all, 0);
        }
        all[..need_all].fill(0);
        if !dec.decode(mode, &packed[..need_packed], size, &mut all[..need_all]) {
            return false;
        }
        out.copy_from_slice(&all[skip..need_all]);
        if let DsSource::File { file, offset } = chunk_src
            && chunk_cache_enabled()
        {
            chunk_cache_insert(file, size as u32, offset, all[..need_all].to_vec());
        }
        if packed.capacity() > BCPACK_SCRATCH_RETAIN_CAP {
            *packed = Vec::new();
        }
        if all.capacity() > BCPACK_SCRATCH_RETAIN_CAP {
            *all = Vec::new();
        }
        true
    })
}

/// Fill `out` with the neutral block of `mode`, aligned to the destination start.
fn bcpack_fill(mode: u8, out: &mut [u8]) {
    let b = bcpack_fill_block(mode);
    for (i, x) in out.iter_mut().enumerate() {
        *x = b[i % b.len()];
    }
}

// Recent DirectStorage memory writes (`0x4da6315` diagnosis: which request last wrote a blob).
struct DsWrite {
    dst: u64,
    len: u64,
    hr: HResult,
    t: f64,
}

static DS_WRITES: Mutex<std::collections::VecDeque<DsWrite>> = Mutex::new(std::collections::VecDeque::new());
static DIAG_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Seconds on the shared diagnostic clock (started by the first call; `hamlet-hle` starts it at
/// boot so DirectStorage and page-alias rings line up).
pub fn diag_clock() -> f64 {
    DIAG_EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

fn record_ds_write(dst: u64, len: u64, hr: HResult) {
    let t = diag_clock();
    if let Ok(mut w) = DS_WRITES.lock() {
        if w.len() >= 4096 {
            w.pop_front();
        }
        w.push_back(DsWrite { dst, len, hr, t });
    }
}

/// The kept DirectStorage writes that cover `addr` (newest last). Uses `try_lock`, so it is safe
/// to call from the exception handler; empty when the ring is busy.
pub fn ds_writes_covering(addr: u64) -> Vec<String> {
    let Ok(w) = DS_WRITES.try_lock() else { return vec!["ds-writes: busy".to_string()] };
    w.iter()
        .filter(|e| addr >= e.dst && addr - e.dst < e.len)
        .map(|e| format!("t={:.3} dst={:#x} len={:#x} hr={:#010x}", e.t, e.dst, e.len, e.hr as u32))
        .collect()
}

/// Result of one executed request.
#[derive(Debug, Clone, Copy, Default)]
struct DsDone {
    written: usize,
    raw_fallback: bool,
    /// Served from the whole-chunk cache (a fill or a hit).
    cached: bool,
    /// A BCPack request the user-supplied decoder decoded (not the neutral fill).
    bcpack_decoded: bool,
}

/// Produce a request's output into `out_ptr` (`out_len` bytes writable).
///
/// # Safety
/// `out_ptr` must be writable for `out_len` bytes; see [`execute_request`].
/// `tile_split`: the destination starts on a 64 KiB tile and is a whole number of tiles, the
/// shape of the title's per-slice split reads (an overflowing head read is then served from the
/// whole chunk; any other overflowing read, a "clip", fails as before).
unsafe fn produce(
    rt: &D3D12XRuntime,
    src: DsSource,
    size: u32,
    transform: DsTransform,
    out_ptr: *mut u8,
    out_len: usize,
    tile_split: bool,
) -> Result<DsDone, HResult> {
    let size = size as usize;
    match transform {
        DsTransform::BcPack { mode } => {
            let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
            let decoded = unsafe { bcpack_produce(rt, bcpack_decoder(), src, size, mode, out) };
            if decoded {
                BCPACK_DECODED.fetch_add(1, Ordering::Relaxed);
            } else {
                bcpack_fill(mode, out);
                BCPACK_FILLS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(DsDone { written: out_len, raw_fallback: false, cached: false, bcpack_decoded: decoded })
        }
        DsTransform::Copy => {
            debug_assert!(size <= out_len);
            if let DsSource::Memory(p) = src {
                // `copy` (memmove) so an overlapping request cannot corrupt itself.
                unsafe { std::ptr::copy(p as *const u8, out_ptr, size) };
            } else {
                let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, size) };
                unsafe { read_source(rt, src, out) }?;
            }
            Ok(DsDone { written: size, raw_fallback: false, cached: false, bcpack_decoded: false })
        }
        DsTransform::Zlib => {
            if let DsSource::File { file, offset } = src
                && chunk_cache_enabled()
            {
                let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
                if let Some(n) = chunk_cache_lookup(file, size as u32, offset, out) {
                    CC_HITS.fetch_add(1, Ordering::Relaxed);
                    return Ok(DsDone { written: n, raw_fallback: false, cached: true, bcpack_decoded: false });
                }
            }
            let staged;
            let input: &[u8] = match src {
                DsSource::Memory(p) => unsafe { std::slice::from_raw_parts(p as *const u8, size) },
                _ => {
                    let mut v = vec![0u8; size];
                    unsafe { read_source(rt, src, &mut v) }?;
                    staged = v;
                    &staged
                }
            };
            let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
            match inflate_into(input, out) {
                // The request covers only the head of a compressed chunk: inflate all of it,
                // deliver the head and keep the rest for the requests that follow. Reads that
                // are not tile-shaped ("clips") are served too. Phase 2C refused them because a
                // clip overwrote a staging blob; that was the page-number collision fixed in
                // phase 2D (`xmem::PAGE_NUMBER_STEP`). `HAMLET_DS_CLIPS=0` refuses them again.
                Err(DS_E_INSUFFICIENT_BUFFER) if (!tile_split && !clips_enabled()) || !chunk_cache_enabled() => {
                    CC_CLIPS_REFUSED.fetch_add(1, Ordering::Relaxed);
                    Err(DS_E_INSUFFICIENT_BUFFER)
                }
                Err(DS_E_INSUFFICIENT_BUFFER) => {
                    let all = inflate_all(input, CHUNK_MAX_OUT)?;
                    let n = out.len().min(all.len());
                    out[..n].copy_from_slice(&all[..n]);
                    if let DsSource::File { file, offset } = src {
                        chunk_cache_insert(file, size as u32, offset, all);
                    }
                    CC_FILLS.fetch_add(1, Ordering::Relaxed);
                    Ok(DsDone { written: n, raw_fallback: false, cached: true, bcpack_decoded: false })
                }
                Err(DS_E_INVALID_DATA) if matches!(src, DsSource::File { .. }) => {
                    CC_MISSES.fetch_add(1, Ordering::Relaxed);
                    Err(DS_E_INVALID_DATA)
                }
                r => r.map(|r| DsDone { written: r.len, raw_fallback: r.raw_fallback, cached: false, bcpack_decoded: false }),
            }
        }
    }
}

/// Execute one snapshotted request. Runs on `Submit`.
///
/// # Safety
/// The destination (and memory / page source) recorded at enqueue time must still be valid, as
/// the API requires until the covering status / fence completes.
unsafe fn execute_request(rt: &D3D12XRuntime, req: &DsRequest) -> Result<DsDone, HResult> {
    let (src, size, dst, dst_size, transform) = match *req {
        DsRequest::Failed { hr } => return Err(hr),
        DsRequest::Transfer { src, size, dst, dst_size, transform, .. } => (src, size, dst, dst_size, transform),
    };
    let out_len = if transform == DsTransform::Copy { size } else { dst_size } as usize;
    let tiles = out_len > 0 && out_len % PHYSICAL_PAGE_BYTES == 0;
    match dst {
        DsDestination::Memory(p) => {
            let guard = crate::mirror_sync::begin_kernel_write_target(p, out_len);
            let split = tiles && p % PHYSICAL_PAGE_BYTES == 0;
            let res = unsafe { produce(rt, src, size, transform, p as *mut u8, out_len, split) };
            match &res {
                Ok(done) => {
                    crate::pagetrack::record_range(p as u64, done.written as u64, crate::pagetrack::WriterKind::DirectStorage);
                    guard.finish(done.written);
                    crate::mirror_sync::mark_host_range_tier2_dirty(p as u64, done.written as u64);
                }
                Err(_) => {
                    guard.finish(0);
                }
            }
            res
        }
        DsDestination::Pages { array, offset } => {
            let acc = physical_page_accessor().ok_or(E_NOTIMPL)?;
            let mut staged = vec![0u8; out_len];
            let split = tiles && offset == 0;
            let done = unsafe { produce(rt, src, size, transform, staged.as_mut_ptr(), out_len, split) }?;
            let bytes = &staged[..done.written];
            let page_va_fn = physical_page_va_lookup();
            unsafe {
                for_each_page_piece(array, offset, bytes.len(), |page, off, range| {
                    let ok = (acc.write)(page, off, &bytes[range.clone()]);
                    if ok && let Some(lookup) = page_va_fn && let Some(va) = lookup(page) {
                        let dst_va = va.saturating_add(off as u64);
                        let piece_len = range.len() as u64;
                        crate::pagetrack::record_range(dst_va, piece_len, crate::pagetrack::WriterKind::DirectStorage);
                        ds_mark_textures_dirty(rt, dst_va, piece_len);
                    }
                    ok
                })
            }?;
            Ok(done)
        }
    }
}

/// One-line description of a request for the event log, plus the host file it reads.
fn describe_request(rt: &D3D12XRuntime, req: &DsRequest) -> (String, Option<String>) {
    let DsRequest::Transfer { src, size, dst, dst_size, transform, options, .. } = *req else {
        return ("failed-at-enqueue".to_string(), None);
    };
    let (src_text, path) = match src {
        DsSource::File { file, offset } => {
            let path = match rt.proxy_of(file as *mut c_void, iface::DSTORAGE_FILE).map(|o| &o.state) {
                Some(ProxyState::Service(ServiceState::DsFile { path, .. })) => Some(path.clone()),
                _ => None,
            };
            (format!("file={file:#x} offset={offset:#x}"), path)
        }
        DsSource::Memory(p) => (format!("memory={p:#x}"), None),
        DsSource::Pages { array, offset } => (format!("src-pages={array:#x}+{offset:#x}"), None),
    };
    let dst_text = match dst {
        DsDestination::Memory(p) => format!("dst={p:#x}"),
        DsDestination::Pages { array, offset } => {
            let first = unsafe { (array as *const u64).read_unaligned() };
            let pages = (offset + dst_size as usize).div_ceil(PHYSICAL_PAGE_BYTES);
            format!("dst-pages={array:#x} first-page={first:#x} page-offset={offset:#x} pages={pages}")
        }
    };
    (
        format!("options={options:#x} {transform:?} {src_text} size={size:#x} {dst_text} dst_size={dst_size:#x}"),
        path,
    )
}

/// Optional per-request texture log (`HAMLET_DS_TEXLOG` = file path): one line per request whose
/// destination lies in a texture resource, naming the resource's desc and where the request
/// lands in Hamlet's layout of it. Diagnosis only; nothing else reads it.
pub(crate) fn diag_log(make: impl FnOnce() -> String) {
    use std::io::Write;
    static LOG: std::sync::OnceLock<Option<(Mutex<std::fs::File>, std::time::Instant)>> = std::sync::OnceLock::new();
    let Some((file, start)) = LOG
        .get_or_init(|| {
            let path = std::env::var_os("HAMLET_DS_TEXLOG")?;
            std::fs::File::create(path).ok().map(|f| (Mutex::new(f), std::time::Instant::now()))
        })
        .as_ref()
    else {
        return;
    };
    let line = format!("{:.3} {}\n", start.elapsed().as_secs_f64(), make());
    let _ = file.lock().unwrap().write_all(line.as_bytes());
}

/// [`diag_log`] for other crates (one line into the `HAMLET_DS_TEXLOG` file, if set).
pub fn diag_line(make: impl FnOnce() -> String) {
    diag_log(make);
}

fn xtrace_file() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    static LOG: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = std::env::var_os("HAMLET_XTRACE")?;
        std::fs::File::create(path).ok().map(|f| Mutex::new(std::io::BufWriter::with_capacity(1 << 20, f)))
    })
    .as_ref()
}

/// `true` when the full memory / DirectStorage call trace is on (`HAMLET_XTRACE` = file path).
pub fn xtrace_on() -> bool {
    xtrace_file().is_some()
}

/// One line of the call trace (`HAMLET_XTRACE`): every XMem call, page-mapping change and
/// DirectStorage request, stamped with the shared diagnostic clock and the calling thread.
/// Diagnosis only; buffered, flushed by [`xtrace_flush`].
pub fn xtrace(make: impl FnOnce() -> String) {
    use std::io::Write;
    let Some(f) = xtrace_file() else { return };
    let line = format!("{:.6} {:?} {}\n", diag_clock(), std::thread::current().id(), make());
    if let Ok(mut g) = f.lock() {
        let _ = g.write_all(line.as_bytes());
    }
}

/// Write out the buffered call trace (`try_lock`, so it is safe in the exception handler).
pub fn xtrace_flush() {
    use std::io::Write;
    if let Some(f) = xtrace_file()
        && let Ok(mut g) = f.try_lock()
    {
        let _ = g.flush();
    }
}

/// A page list as text, runs of neighbouring pages (16 apart) folded: `0x100+3` = pages 0x100,
/// 0x110, 0x120.
pub fn page_runs_text(pages: &[u64]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < pages.len() {
        let mut n = 1;
        while i + n < pages.len() && pages[i + n] == pages[i] + 16 * n as u64 {
            n += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out += &if n == 1 { format!("{:#x}", pages[i]) } else { format!("{:#x}+{n}", pages[i]) };
        i += n;
    }
    out
}

/// The page handles a DirectStorage page-array span names right now, as text (`?` if unreadable).
fn page_span_text(array: usize, offset: usize, len: usize) -> String {
    let n = (offset + len).div_ceil(PHYSICAL_PAGE_BYTES).max(1);
    match sys::try_read(array, n * 8) {
        Some(b) => {
            let v: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            page_runs_text(&v)
        }
        None => "?".to_string(),
    }
}

/// `dim fmt WxHxD mips layout flags` of a desc, for [`diag_log`].
pub(crate) fn desc_text(d: &ResourceDesc) -> String {
    format!(
        "dim={} fmt={} {}x{}x{} mips={} layout={:#x} flags={:#x}",
        d.dimension, d.format, d.width, d.height, d.depth_or_array_size, d.mip_levels, d.layout, d.flags
    )
}

fn ds_texture_log(rt: &D3D12XRuntime, raw: &DsRequestRaw) {
    diag_log(|| {
        let mut s = format!(
            "ds options={:#x} dst={:#x} page_off={:#x} dst_size={:#x} src={:#x} file_offset={:#x} src_size={:#x}",
            raw.options, raw.destination, raw.destination_page_offset, raw.destination_size, raw.source, raw.file_offset, raw.source_size
        );
        if raw.options & (1 << 21) == 0
            && let Some((proxy, base)) = rt.gpu.texture_at(raw.destination)
            && let Some(rs) = rt.resource_state(proxy as *mut c_void)
        {
            s += &format!(" | in res={proxy:#x} off={:#x} {}", raw.destination - base, desc_text(&rs.desc.base()));
        }
        s
    });
}

/// Snapshot the request now; the read / copy / inflate runs on `Submit`, in queue order.
unsafe extern "system" fn dsq_enqueue_request(this: *mut c_void, req: *const DsRequestRaw) {
    let (snap, tag) = unsafe { snapshot_request(this, req) };
    unsafe { rec(this, &tag) };
    if proxy::plausible_ptr(req) {
        ds_texture_log(unsafe { rt(this) }, &unsafe { req.read_unaligned() });
        if xtrace_on() {
            let raw = unsafe { req.read_unaligned() };
            xtrace(|| {
                let pages = if raw.options & (1 << 21) != 0 {
                    page_span_text(raw.destination as usize, (raw.destination_page_offset & 0xFFFF) as usize, raw.destination_size as usize)
                } else {
                    String::new()
                };
                format!(
                    "DSENQ q={:#x} options={:#x} dst={:#x} page_off={:#x} dst_size={:#x} src={:#x} file_offset={:#x} src_size={:#x} pages_now=[{pages}]",
                    this as usize, raw.options, raw.destination, raw.destination_page_offset, raw.destination_size, raw.source, raw.file_offset, raw.source_size
                )
            });
        }
    }
    if let DsRequest::Failed { hr } = snap {
        static REFUSED: AtomicUsize = AtomicUsize::new(0);
        ds_event(&REFUSED, 64, || {
            let raw = if proxy::plausible_ptr(req) { unsafe { req.read_unaligned() } } else { DsRequestRaw::default() };
            (
                format!(
                    "ds EnqueueRequest refused {tag} hr={:#010x} options={:#x} dst={:#x} dst_size={:#x} src={:#x} file_offset={:#x} size={:#x}",
                    hr as u32, raw.options, raw.destination, raw.destination_size, raw.source, raw.file_offset, raw.source_size
                ),
                None,
            )
        });
    }
    let Some(q) = (unsafe { queue_parts(this) }) else {
        release_pending(DsPending::Request(snap));
        return;
    };
    q.requests_total.fetch_add(1, Ordering::Relaxed);
    q.pending.lock().unwrap().push(DsPending::Request(snap));
}

/// The entry is reset to incomplete immediately when enqueued (so a reused status slot never
/// appears complete before `Submit` finishes its preceding requests) and completes on `Submit`
/// with the first failure among the requests it covers (those enqueued since the previous status
/// entry), or `S_OK`.
unsafe extern "system" fn dsq_enqueue_status(this: *mut c_void, array: *mut c_void, index: u32) {
    unsafe { rec(this, "EnqueueStatus") };
    let rt = unsafe { rt(this) };
    let Some(q) = (unsafe { queue_parts(this) }) else { return };
    let Some(entry) = rt.status_entry(array, index) else {
        unsafe { rec(this, "EnqueueStatus(foreign-or-out-of-range)") };
        return;
    };
    unsafe { proxy::com_add_ref(array) };
    let mut pending = q.pending.lock().unwrap_or_else(|p| p.into_inner());
    entry.hr.store(S_OK, Ordering::Relaxed);
    entry.complete.store(false, Ordering::Release);
    pending.push(DsPending::Status { array: array as usize, index });
}

unsafe extern "system" fn dsq_enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    unsafe { rec(this, "EnqueueSignal") };
    let rt = unsafe { rt(this) };
    let Some(q) = (unsafe { queue_parts(this) }) else { return };
    if rt.fence_state(fence).is_none() {
        unsafe { rec(this, "EnqueueSignal(foreign-fence)") };
        return;
    }
    unsafe { proxy::com_add_ref(fence) };
    q.pending.lock().unwrap().push(DsPending::Signal { fence: fence as usize, value });
}

/// m6 p3la: a DirectStorage write into `[p, p + len)` marks the sampled textures it covers
/// dirty, directly (textures in that memory) and through the page map (paged textures whose
/// pool pages it filled), so they are checked on the next present instead of after their
/// back-off. Returns the number of textures marked.
pub(crate) fn ds_mark_textures_dirty(rt: &D3D12XRuntime, p: u64, len: u64) -> usize {
    if len == 0 {
        return 0;
    }
    let mut n = rt.gpu.mark_sampled_dirty(p, len, "DirectStorage");
    for (va, l) in rt.texsrc.mapped_vas_of_host(p, len) {
        n += rt.gpu.mark_sampled_dirty(va, l, "DirectStorage(pages)");
    }
    n
}

/// Count and log what one executed request did beyond a plain success.
unsafe fn note_request_outcome(this: *mut c_void, rt: &D3D12XRuntime, req: &DsRequest, r: &Result<DsDone, HResult>) {
    static FAILED: AtomicUsize = AtomicUsize::new(0);
    static SHORT: AtomicUsize = AtomicUsize::new(0);
    static BCPACK: AtomicUsize = AtomicUsize::new(0);
    static PAGES: AtomicUsize = AtomicUsize::new(0);
    static FALLBACK: AtomicUsize = AtomicUsize::new(0);
    let DsRequest::Transfer { dst, dst_size, transform, .. } = *req else { return };
    if let DsDestination::Memory(p) = dst {
        record_ds_write(p as u64, dst_size as u64, r.as_ref().map_or_else(|hr| *hr, |_| S_OK));
        if r.is_ok() {
            ds_mark_textures_dirty(rt, p as u64, dst_size as u64);
        }
    }
    match r {
        Err(hr) => ds_event(&FAILED, 64, || {
            let (d, p) = describe_request(rt, req);
            (format!("ds Submit request failed hr={:#010x} {d}", *hr as u32), p)
        }),
        Ok(done) => {
            if done.cached {
                static CACHED: AtomicUsize = AtomicUsize::new(0);
                ds_event(&CACHED, 64, || {
                    let (d, p) = describe_request(rt, req);
                    (format!("ds Submit served from the chunk cache {d}"), p)
                });
            }
            if transform == DsTransform::Zlib && done.written < dst_size as usize {
                unsafe { rec(this, "Submit(zlib-short-output)") };
                ds_event(&SHORT, 64, || {
                    let (d, p) = describe_request(rt, req);
                    (format!("ds Submit zlib short output written={:#x} {d}", done.written), p)
                });
            }
            if done.raw_fallback {
                unsafe { rec(this, "Submit(zlib-raw-deflate-fallback)") };
                ds_event(&FALLBACK, 16, || {
                    let (d, p) = describe_request(rt, req);
                    (format!("ds Submit zlib header decoded as raw deflate {d}"), p)
                });
            }
            if let DsTransform::BcPack { .. } = transform
                && done.bcpack_decoded
            {
                unsafe { rec(this, "Submit(bcpack-decoded)") };
            } else if let DsTransform::BcPack { .. } = transform {
                unsafe { rec(this, "Submit(bcpack-placeholder-neutral-fill)") };
                ds_event(&BCPACK, 64, || {
                    let (d, p) = describe_request(rt, req);
                    (format!("ds Submit BCPack placeholder neutral fill {d}"), p)
                });
            }
            if let DsDestination::Pages { .. } = dst {
                unsafe { rec(this, "Submit(physical-pages-written)") };
                ds_event(&PAGES, 32, || {
                    let (d, p) = describe_request(rt, req);
                    (format!("ds Submit physical-page write written={:#x} {d}", done.written), p)
                });
            }
        }
    }
}

/// `HAMLET_DS_TIMING=1`: per-window totals of DirectStorage `Submit` work (requests,
/// bytes, time by transform, slowest request), logged every 2 s while requests run.
mod ds_timing {
    use std::sync::Mutex;
    use std::time::Instant;
    #[derive(Default)]
    pub struct Window {
        pub start: Option<Instant>,
        pub submits: u64,
        pub submit_us: u64,
        /// `[copy, zlib, bcpack, other]`: requests, µs, output bytes.
        pub n: [u64; 4],
        pub us: [u64; 4],
        pub bytes: [u64; 4],
        pub max_us: u64,
        pub max_desc: String,
        pub threads: std::collections::BTreeMap<u32, u64>,
    }
    pub static W: Mutex<Option<Window>> = Mutex::new(None);
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("HAMLET_DS_TIMING").is_ok_and(|v| v == "1"))
    }
}

unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
}

fn ds_timing_note(kind: usize, us: u64, bytes: u64, desc: impl FnOnce() -> String) {
    let mut g = ds_timing::W.lock().unwrap_or_else(|p| p.into_inner());
    let w = g.get_or_insert_with(Default::default);
    w.n[kind] += 1;
    w.us[kind] += us;
    w.bytes[kind] += bytes;
    if us > w.max_us {
        w.max_us = us;
        w.max_desc = desc();
    }
}

fn ds_timing_submit(us: u64) {
    let mut g = ds_timing::W.lock().unwrap_or_else(|p| p.into_inner());
    let w = g.get_or_insert_with(Default::default);
    let start = *w.start.get_or_insert_with(std::time::Instant::now);
    w.submits += 1;
    w.submit_us += us;
    *w.threads.entry(unsafe { GetCurrentThreadId() }).or_insert(0) += us;
    if start.elapsed().as_secs_f64() >= 2.0 {
        let w = g.take().unwrap();
        let secs = start.elapsed().as_secs_f64();
        let threads: Vec<String> = w.threads.iter().map(|(t, us)| format!("{t}:{:.0}ms", *us as f64 / 1e3)).collect();
        eprintln!(
            "[hamlet-d3d12x] ds-timing {secs:.1}s submits={} in {:.0}ms | copy {} {:.0}ms {}KiB | zlib {} {:.0}ms {}KiB | bcpack {} {:.0}ms {}KiB | other {} {:.0}ms | max {:.1}ms ({}) | threads [{}]",
            w.submits,
            w.submit_us as f64 / 1e3,
            w.n[0], w.us[0] as f64 / 1e3, w.bytes[0] >> 10,
            w.n[1], w.us[1] as f64 / 1e3, w.bytes[1] >> 10,
            w.n[2], w.us[2] as f64 / 1e3, w.bytes[2] >> 10,
            w.n[3], w.us[3] as f64 / 1e3,
            w.max_us as f64 / 1e3,
            w.max_desc,
            threads.join(" ")
        );
    }
}

/// `true` unless `HAMLET_DS_PARALLEL=0`: execute independent DirectStorage file requests in a
/// submitted batch across the persistent worker pool while preserving exact FIFO semantics for
/// chunk-cache slices (with active chunk keys pinned during execution), overlapping destinations,
/// status/signal/event barriers, and errors. Note: when `HAMLET_XTRACE` is enabled, batches run
/// sequentially so call traces stay strictly ordered.
fn ds_parallel_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_DS_PARALLEL").map_or(true, |v| v != "0"))
}

fn ds_worker_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("HAMLET_DS_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get().saturating_sub(2)).unwrap_or(4).min(8))
            .clamp(1, 12)
    })
}

fn ds_out_len(req: &DsRequest) -> usize {
    match *req {
        DsRequest::Failed { .. } => 0,
        DsRequest::Transfer { size, dst_size, transform, .. } => {
            (if transform == DsTransform::Copy { size } else { dst_size }) as usize
        }
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

/// Partition a homogeneous batch of `DsSource::File` transfers (either all `Memory` destinations
/// or all `Pages` destinations) into independent sequential chains. Every chain holds original
/// indices in strictly ascending FIFO order. Returns `None` if a page array cannot be inspected
/// safely (caller falls back to sequential execution).
pub(crate) fn partition_ds_chains(batch: &[DsRequest], is_pages: bool) -> Option<Vec<Vec<usize>>> {
    let n = batch.len();
    if n <= 1 {
        return Some(if n == 1 { vec![vec![0]] } else { Vec::new() });
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut by_chunk: std::collections::HashMap<(usize, u32), Vec<(u64, u64, usize)>> =
        std::collections::HashMap::with_capacity(n);
    let mut mem_spans: Vec<(u64, u64, usize)> = if is_pages { Vec::new() } else { Vec::with_capacity(n) };
    let mut by_page: std::collections::HashMap<u64, usize> = if is_pages { std::collections::HashMap::with_capacity(n * 4) } else { std::collections::HashMap::new() };

    for (i, req) in batch.iter().enumerate() {
        let DsRequest::Transfer { src: DsSource::File { file, offset }, size, dst, transform, .. } = *req else {
            return None;
        };
        // Only compressed transforms (Zlib / BcPack) read or populate `CHUNK_CACHE`; plain Copy
        // requests sharing `(file, size)` are independent unless their destinations overlap.
        // Furthermore, compressed slices can only belong to the same split chunk if their file
        // offsets lie within `BCPACK_SPLIT_MAX` (BCPack) or `CHUNK_MAX_OUT` (Zlib).
        if transform != DsTransform::Copy {
            let max_span = match transform {
                DsTransform::BcPack { .. } => BCPACK_SPLIT_MAX,
                _ => CHUNK_MAX_OUT as u64,
            };
            by_chunk.entry((file, size)).or_default().push((offset, max_span, i));
        }
        let out_len = ds_out_len(req);
        match (is_pages, dst) {
            (false, DsDestination::Memory(p)) => {
                let start = p as u64;
                let end = start.saturating_add(out_len as u64);
                if end > start {
                    mem_spans.push((start, end, i));
                }
            }
            (true, DsDestination::Pages { array, offset }) => {
                if out_len > 0 {
                    let pages = (offset + out_len).div_ceil(PHYSICAL_PAGE_BYTES);
                    let raw = sys::try_read(array, pages * 8)?;
                    for chunk in raw.chunks_exact(8) {
                        let pg = u64::from_le_bytes(chunk.try_into().unwrap());
                        if let Some(&prev) = by_page.get(&pg) {
                            uf_union(&mut parent, prev, i);
                        } else {
                            by_page.insert(pg, i);
                        }
                    }
                }
            }
            _ => return None,
        }
    }

    for mut group in by_chunk.into_values() {
        if group.len() <= 1 {
            continue;
        }
        group.sort_unstable_by_key(|&(off, _, idx)| (off, idx));
        for pair in group.windows(2) {
            let (off_a, span_a, idx_a) = pair[0];
            let (off_b, span_b, idx_b) = pair[1];
            if off_b.saturating_sub(off_a) <= span_a.max(span_b) {
                uf_union(&mut parent, idx_a, idx_b);
            }
        }
    }

    if !is_pages && mem_spans.len() > 1 {
        mem_spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
        let mut cur_end = mem_spans[0].1;
        let mut cur_owner = mem_spans[0].2;
        for &(s, e, idx) in &mem_spans[1..] {
            if s < cur_end {
                uf_union(&mut parent, cur_owner, idx);
                if e > cur_end {
                    cur_end = e;
                }
            } else {
                cur_end = e;
                cur_owner = idx;
            }
        }
    }

    let mut groups: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for i in 0..n {
        let r = uf_find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut weighted: Vec<(usize, Vec<usize>)> = groups
        .into_values()
        .map(|chain| {
            let weight: usize = chain.iter().map(|&i| ds_out_len(&batch[i])).sum();
            (weight, chain)
        })
        .collect();
    // Longest-job-first scheduling so large BC7/zlib chunks start immediately without tail stragglers.
    weighted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1[0].cmp(&b.1[0])));
    let chains: Vec<Vec<usize>> = weighted.into_iter().map(|(_, c)| c).collect();
    Some(chains)
}

unsafe fn finish_ds_request(
    this: *mut c_void,
    rt: &D3D12XRuntime,
    q: QueueParts<'_>,
    req: &DsRequest,
    r: Result<DsDone, HResult>,
    us: u64,
) {
    if ds_timing::on() {
        let (kind, bytes) = match *req {
            DsRequest::Transfer { transform: DsTransform::Copy, size, .. } => (0, size as u64),
            DsRequest::Transfer { transform: DsTransform::Zlib, dst_size, .. } => (1, dst_size as u64),
            DsRequest::Transfer { transform: DsTransform::BcPack { .. }, dst_size, .. } => (2, dst_size as u64),
            _ => (3, 0),
        };
        ds_timing_note(kind, us, bytes, || describe_request(rt, req).0);
    }
    xtrace(|| match &r {
        Ok(d) => format!("DSDONE written={:#x} cached={}", d.written, d.cached),
        Err(hr) => format!("DSDONE hr={:#010x}", *hr as u32),
    });
    if !matches!(req, DsRequest::Failed { .. }) {
        unsafe { note_request_outcome(this, rt, req, &r) };
    }
    if let Err(hr) = r {
        unsafe { rec(this, &format!("Submit(request-failed:{:#010x})", hr as u32)) };
        q.requests_failed.fetch_add(1, Ordering::Relaxed);
        let _ = q.failed_since_status.compare_exchange(S_OK, hr, Ordering::Relaxed, Ordering::Relaxed);
        if let Some(ev) = q.error_event.lock().unwrap().as_ref() {
            sys::set_event(ev.0 as *mut c_void);
        }
    }
}

unsafe fn flush_ds_batch(this: *mut c_void, rt: &D3D12XRuntime, q: QueueParts<'_>, batch: &mut Vec<DsRequest>, is_pages: bool) {
    if batch.is_empty() {
        return;
    }
    let items = std::mem::take(batch);
    let workers = ds_worker_count();
    let chains = if ds_parallel_enabled() && !xtrace_on() && workers > 1 && items.len() > 1 {
        partition_ds_chains(&items, is_pages)
    } else {
        None
    };
    if let Some(chains) = chains
        && chains.len() > 1
    {
        // Pin every `(file, size)` key that appears in a multi-request compressed chain so
        // concurrent chains cannot evict each other's head chunk from the global 64 MiB LRU.
        let mut pin_keys: Vec<(usize, u32)> = Vec::new();
        for chain in &chains {
            if chain.len() > 1 {
                for &idx in chain {
                    if let DsRequest::Transfer { src: DsSource::File { file, .. }, size, transform, .. } = items[idx]
                        && transform != DsTransform::Copy
                        && !pin_keys.contains(&(file, size))
                    {
                        pin_keys.push((file, size));
                    }
                }
            }
        }
        let _chunk_pins = ChunkPinGuard::new(pin_keys);
        let results: Vec<Mutex<Option<(Result<DsDone, HResult>, u64)>>> =
            (0..items.len()).map(|_| Mutex::new(None)).collect();
        crate::bvh::parallel_run_ds(workers.min(chains.len()), chains.len(), &|ci| {
            for &idx in &chains[ci] {
                let t_req = std::time::Instant::now();
                let r = unsafe { execute_request(rt, &items[idx]) };
                let us = t_req.elapsed().as_micros() as u64;
                *results[idx].lock().unwrap_or_else(|p| p.into_inner()) = Some((r, us));
            }
        });
        drop(_chunk_pins);
        for (req, slot) in items.into_iter().zip(results.into_iter()) {
            let (r, us) = slot.into_inner().unwrap_or_else(|p| p.into_inner()).expect("every chain item executed");
            unsafe { finish_ds_request(this, rt, q, &req, r, us) };
            release_pending(DsPending::Request(req));
        }
        return;
    }
    for req in items {
        if xtrace_on()
            && let DsRequest::Transfer { dst, dst_size, size, transform, .. } = req
        {
            xtrace(|| match dst {
                DsDestination::Pages { array, offset } => {
                    let len = if transform == DsTransform::Copy { size } else { dst_size } as usize;
                    format!("DSEXEC dst-pages={array:#x} page_off={offset:#x} len={len:#x} pages_now=[{}]", page_span_text(array, offset, len))
                }
                DsDestination::Memory(p) => format!("DSEXEC dst={p:#x} dst_size={dst_size:#x}"),
            });
        }
        let t_req = std::time::Instant::now();
        let r = unsafe { execute_request(rt, &req) };
        let us = t_req.elapsed().as_micros() as u64;
        unsafe { finish_ds_request(this, rt, q, &req, r, us) };
        release_pending(DsPending::Request(req));
    }
}

unsafe extern "system" fn dsq_submit(this: *mut c_void) {
    unsafe { rec(this, "Submit") };
    let t_submit = std::time::Instant::now();
    let rt = unsafe { rt(this) };
    let Some(q) = (unsafe { queue_parts(this) }) else { return };
    q.submits.fetch_add(1, Ordering::Relaxed);
    // Serialize execution per queue so concurrent Submit() calls strictly preserve FIFO order:
    // a later status/signal/event can never complete before earlier requests on this queue have
    // finished writing to destination memory. Enqueue* only takes `q.pending`, never `exec_lock`.
    let _exec = q.exec_lock.lock().unwrap_or_else(|p| p.into_inner());
    let work: Vec<DsPending> = q.pending.lock().unwrap_or_else(|p| p.into_inner()).drain(..).collect();
    xtrace(|| format!("DSSUBMIT q={:#x} items={}", this as usize, work.len()));
    let mut batch: Vec<DsRequest> = Vec::new();
    let mut batch_pages = false;
    for p in work {
        match p {
            DsPending::Request(req) => {
                let batchable_dst = match req {
                    DsRequest::Transfer { src: DsSource::File { .. }, dst: DsDestination::Memory(_), .. } => Some(false),
                    DsRequest::Transfer { src: DsSource::File { .. }, dst: DsDestination::Pages { .. }, .. } => Some(true),
                    _ => None,
                };
                if let Some(is_pages) = batchable_dst {
                    if !batch.is_empty() && batch_pages != is_pages {
                        unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
                    }
                    batch_pages = is_pages;
                    batch.push(req);
                } else {
                    unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
                    let t_req = std::time::Instant::now();
                    let r = unsafe { execute_request(rt, &req) };
                    let us = t_req.elapsed().as_micros() as u64;
                    unsafe { finish_ds_request(this, rt, q, &req, r, us) };
                    release_pending(DsPending::Request(req));
                }
            }
            DsPending::Status { array, index } => {
                unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
                xtrace(|| format!("DSSTATUS array={array:#x} index={index}"));
                let hr = q.failed_since_status.swap(S_OK, Ordering::Relaxed);
                if let Some(e) = rt.status_entry(array as *mut c_void, index) {
                    e.hr.store(hr, Ordering::Relaxed);
                    e.complete.store(true, Ordering::Release);
                }
                release_pending(DsPending::Status { array, index });
            }
            DsPending::Signal { fence, value } => {
                unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
                xtrace(|| format!("DSSIGNAL fence={fence:#x} value={value}"));
                if let Some(f) = rt.fence_state(fence as *mut c_void) {
                    f.signal(value);
                }
                release_pending(DsPending::Signal { fence, value });
            }
            DsPending::SetEvent { handle } => {
                unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
                sys::set_event(handle as *mut c_void);
                release_pending(DsPending::SetEvent { handle });
            }
        }
    }
    unsafe { flush_ds_batch(this, rt, q, &mut batch, batch_pages) };
    if ds_timing::on() {
        ds_timing_submit(t_submit.elapsed().as_micros() as u64);
    }
}

unsafe extern "system" fn dsq_get_error_event(this: *mut c_void) -> *mut c_void {
    unsafe { rec(this, "GetErrorEvent") };
    match unsafe { svc(this) } {
        ServiceState::DsQueue { error_event, .. } => {
            let mut g = error_event.lock().unwrap();
            g.get_or_insert_with(|| OwnedEvent(sys::create_event(true) as usize)).0 as *mut c_void
        }
        _ => std::ptr::null_mut(),
    }
}

unsafe extern "system" fn dsq_enqueue_set_event(this: *mut c_void, handle: *mut c_void) {
    unsafe { rec(this, "EnqueueSetEvent") };
    if let Some(q) = unsafe { queue_parts(this) } {
        q.pending.lock().unwrap().push(DsPending::SetEvent { handle: handle as usize });
    }
}

pub static DS_QUEUE_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(ds_queue_unimpl_slot, 17);
    proxy::fill_unknown(&mut t);
    t[3] = dsq_enqueue_request as *const ();
    t[4] = dsq_enqueue_status as *const ();
    t[5] = dsq_enqueue_signal as *const ();
    t[6] = dsq_submit as *const ();
    t[7] = ds_queue_named_slot::<7> as *const (); // CancelRequestsWithTag
    t[8] = ds_queue_named_slot::<8> as *const (); // Close
    t[9] = dsq_get_error_event as *const ();
    t[10] = ds_queue_named_slot::<10> as *const (); // RetrieveErrorRecord
    t[11] = ds_queue_named_slot::<11> as *const (); // Query
    t[12] = dsq_enqueue_set_event as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IDStorageFileX (6 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(ds_file_unimpl_slot, ds_file_named_slot, iface::DSTORAGE_FILE);

unsafe extern "system" fn dsfile_close(this: *mut c_void) {
    unsafe {
        rec(this, "Close");
        if let ServiceState::DsFile {
            file,
            #[cfg(windows)]
            overlapped,
            ..
        } = svc(this)
        {
            file.write().unwrap().take();
            #[cfg(windows)]
            overlapped.write().unwrap().take();
        }
        chunk_cache_forget(this as usize);
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn DuplicateHandle(
        src_process: *mut c_void,
        src: *mut c_void,
        dst_process: *mut c_void,
        dst: *mut *mut c_void,
        access: u32,
        inherit: i32,
        options: u32,
    ) -> i32;
}

/// `HANDLE GetHandle()`. The API hands out a handle the caller closes with `CloseHandle`,
/// so this returns a duplicate of the open file's handle (same access, not inheritable);
/// the title closing it never closes the handle requests read through.
/// `INVALID_HANDLE_VALUE` once the file is closed (or if duplication fails).
unsafe extern "system" fn dsfile_get_handle(this: *mut c_void) -> *mut c_void {
    unsafe { rec(this, "GetHandle") };
    let ServiceState::DsFile { file, .. } = (unsafe { svc(this) }) else { return INVALID_HANDLE_VALUE };
    let guard = file.read().unwrap();
    let Some(_f) = guard.as_ref() else {
        unsafe { rec(this, "GetHandle(closed)") };
        return INVALID_HANDLE_VALUE;
    };
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        const DUPLICATE_SAME_ACCESS: u32 = 0x2;
        let mut out = std::ptr::null_mut();
        let ok = unsafe {
            let me = GetCurrentProcess();
            DuplicateHandle(me, _f.as_raw_handle(), me, &mut out, 0, 0, DUPLICATE_SAME_ACCESS)
        };
        if ok != 0 && !out.is_null() { out } else { INVALID_HANDLE_VALUE }
    }
    #[cfg(not(windows))]
    {
        INVALID_HANDLE_VALUE
    }
}

pub static DS_FILE_VTBL: RawVtbl<6> = {
    let mut t = fallback_slots!(ds_file_unimpl_slot, 6);
    proxy::fill_unknown(&mut t);
    t[3] = dsfile_close as *const ();
    t[4] = dsfile_get_handle as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IDStorageStatusArrayX (6 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(ds_status_unimpl_slot, ds_status_named_slot, iface::DSTORAGE_STATUS_ARRAY);

/// `bool IsComplete(UINT32 index)` — C++ `bool` comes back in `al`.
unsafe extern "system" fn dsstatus_is_complete(this: *mut c_void, index: u32) -> bool {
    unsafe { rec(this, "IsComplete") };
    match unsafe { svc(this) } {
        ServiceState::DsStatusArray { entries } => {
            entries.get(index as usize).is_some_and(|e| e.complete.load(Ordering::Acquire))
        }
        _ => false,
    }
}

unsafe extern "system" fn dsstatus_get_hresult(this: *mut c_void, index: u32) -> HResult {
    unsafe { rec(this, "GetHResult") };
    match unsafe { svc(this) } {
        ServiceState::DsStatusArray { entries } => match entries.get(index as usize) {
            Some(e) if e.complete.load(Ordering::Acquire) => e.hr.load(Ordering::Relaxed),
            // Not yet complete: E_PENDING.
            Some(_) => 0x8000_000Au32 as i32,
            None => E_INVALIDARG,
        },
        _ => E_FAIL,
    }
}

pub static DS_STATUS_VTBL: RawVtbl<6> = {
    let mut t = fallback_slots!(ds_status_unimpl_slot, 6);
    proxy::fill_unknown(&mut t);
    t[3] = dsstatus_is_complete as *const ();
    t[4] = dsstatus_get_hresult as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IGameInput (24 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(game_input_unimpl_slot, game_input_named_slot, iface::GAME_INPUT);

/// Microseconds on the QPC timebase, as `GetCurrentTimestamp` reports.
pub fn game_input_timestamp_us() -> u64 {
    (sys::qpc() as u128 * 1_000_000 / sys::qpc_frequency() as u128) as u64
}

unsafe extern "system" fn gi_get_current_timestamp(this: *mut c_void) -> u64 {
    unsafe { rec(this, "GetCurrentTimestamp") };
    game_input_timestamp_us()
}

/// No reading matches: `*out = null`, `GAMEINPUT_E_READING_NOT_FOUND`.
unsafe fn no_reading(out: *mut *mut c_void) -> HResult {
    if proxy::plausible_ptr(out) {
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_READING_NOT_FOUND
}

/// The gamepad device of GameInput object `this` (created on first use; borrowed pointer).
unsafe fn gi_device(this: *mut c_void) -> *mut c_void {
    let ServiceState::GameInput { device, .. } = (unsafe { svc(this) }) else { return std::ptr::null_mut() };
    let mut d = device.lock().unwrap();
    if *d == 0 {
        let rt = unsafe { rt(this) };
        *d = rt.new_service(
            iface::GAME_INPUT_DEVICE,
            "IGameInputDevice",
            GAME_INPUT_DEVICE_VTBL.as_ptr(),
            ServiceState::GameInputDevice { info: GameInputDeviceInfoBlock::xbox_controller() },
        ) as usize;
    }
    *d as *mut c_void
}

fn next_token(this: *mut c_void) -> u64 {
    match unsafe { svc(this) } {
        ServiceState::GameInput { next_callback_token, .. } => next_callback_token.fetch_add(1, Ordering::Relaxed),
        _ => 1,
    }
}

/// Callback tokens registered and not yet unregistered (device callbacks fire only for these).
static LIVE_CALLBACK_TOKENS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// A reading of the current host gamepad state (`None` when `kind` asks for nothing the
/// gamepad reports, or `dev` names another device).
unsafe fn make_reading(this: *mut c_void, kind: u32, dev: *mut c_void, newer_than: Option<u64>) -> Option<*mut c_void> {
    let device = unsafe { gi_device(this) };
    if device.is_null() || (!dev.is_null() && dev != device) {
        return None;
    }
    if kind != 0 && kind & GAME_INPUT_PAD_KINDS == 0 {
        return None;
    }
    let (sequence, pad) = crate::input::current();
    if newer_than.is_some_and(|s| sequence <= s) {
        return None;
    }
    let st = ServiceState::GameInputReading {
        kind: GAME_INPUT_PAD_KINDS,
        sequence,
        timestamp: game_input_timestamp_us(),
        pad,
        device: device as usize,
    };
    Some(unsafe { rt(this) }.new_service(iface::GAME_INPUT_READING, "IGameInputReading", GAME_INPUT_READING_VTBL.as_ptr(), st))
}

/// 4 — `GetCurrentReading(inputKind, device, reading**)`.
unsafe extern "system" fn gi_get_current_reading(this: *mut c_void, kind: u32, dev: *mut c_void, out: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "GetCurrentReading") };
    if !proxy::plausible_ptr(out) {
        return E_INVALIDARG;
    }
    match unsafe { make_reading(this, kind, dev, None) } {
        Some(r) => unsafe { proxy::hand_out(r, out) },
        None => unsafe { no_reading(out) },
    }
}

/// Sequence number of a reading proxy (`None` for anything else).
fn reading_sequence(rt: &D3D12XRuntime, reading: *mut c_void) -> Option<u64> {
    match rt.proxy_of(reading, iface::GAME_INPUT_READING).map(|o| &o.state) {
        Some(ProxyState::Service(ServiceState::GameInputReading { sequence, .. })) => Some(*sequence),
        _ => None,
    }
}

/// 5 — `GetNextReading(reference, inputKind, device, reading**)`: the current state if it
/// is newer than `reference` (Hamlet keeps no history).
unsafe extern "system" fn gi_get_next_reading(
    this: *mut c_void,
    reference: *mut c_void,
    kind: u32,
    dev: *mut c_void,
    out: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "GetNextReading") };
    if !proxy::plausible_ptr(out) {
        return E_INVALIDARG;
    }
    let Some(seq) = reading_sequence(unsafe { rt(this) }, reference) else { return unsafe { no_reading(out) } };
    match unsafe { make_reading(this, kind, dev, Some(seq)) } {
        Some(r) => unsafe { proxy::hand_out(r, out) },
        None => unsafe { no_reading(out) },
    }
}

/// 6 — `GetPreviousReading`: no history is kept.
unsafe extern "system" fn gi_get_previous_reading(
    this: *mut c_void,
    _reference: *mut c_void,
    _kind: u32,
    _dev: *mut c_void,
    out: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "GetPreviousReading");
        no_reading(out)
    }
}

/// 7 — `GetTemporalReading(timestamp, device, reading**)`: the current state.
unsafe extern "system" fn gi_get_temporal_reading(this: *mut c_void, _ts: u64, dev: *mut c_void, out: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "GetTemporalReading") };
    if !proxy::plausible_ptr(out) {
        return E_INVALIDARG;
    }
    match unsafe { make_reading(this, 0, dev, None) } {
        Some(r) => unsafe { proxy::hand_out(r, out) },
        None => unsafe { no_reading(out) },
    }
}

/// 8 — `RegisterReadingCallback(device, inputKind, analogThreshold, context, callback,
/// token*)`: accepted; readings are served by polling only (callbacks never fire).
unsafe extern "system" fn gi_register_reading_callback(
    this: *mut c_void,
    _dev: *mut c_void,
    kind: u32,
    _threshold: f32,
    _ctx: *mut c_void,
    _cb: *mut c_void,
    out_token: *mut u64,
) -> HResult {
    unsafe { rec(this, "RegisterReadingCallback") };
    eprintln!("[hamlet-d3d12x] GameInput: RegisterReadingCallback(kind=0x{kind:x}) accepted (polling only)");
    if proxy::plausible_ptr(out_token) {
        unsafe { *out_token = next_token(this) };
    }
    S_OK
}

/// `GameInputDeviceCallback(token, context, device, timestamp, currentStatus, previousStatus)`.
type DeviceCallback = unsafe extern "system" fn(u64, *mut c_void, *mut c_void, u64, u32, u32);

/// 9 — `RegisterDeviceCallback(device, inputKind, statusFilter, enumerationKind, context,
/// callback, token*)`. Hamlet's gamepad is connected from the start, so a callback whose
/// filters accept it is told so: synchronously before returning for
/// `GameInputBlockingEnumeration` (as the API specifies for already-connected devices),
/// otherwise from a short-lived thread right after the call returns.
unsafe extern "system" fn gi_register_device_callback(
    this: *mut c_void,
    dev: *mut c_void,
    kind_filter: u32,
    status_filter: u32,
    enum_kind: u32,
    ctx: *mut c_void,
    cb: *mut c_void,
    out_token: *mut u64,
) -> HResult {
    unsafe { rec(this, "RegisterDeviceCallback") };
    let token = next_token(this);
    if proxy::plausible_ptr(out_token) {
        unsafe { *out_token = token };
    }
    let device = unsafe { gi_device(this) };
    let kind_ok = kind_filter == 0 || kind_filter & GAME_INPUT_PAD_KINDS != 0;
    let status_ok = status_filter == 0 || status_filter & GAME_INPUT_PAD_STATUS != 0;
    let dev_ok = dev.is_null() || dev == device;
    let fire = kind_ok && status_ok && dev_ok && !device.is_null() && proxy::plausible_ptr(cb as *const u8);
    eprintln!(
        "[hamlet-d3d12x] GameInput: RegisterDeviceCallback(kind=0x{kind_filter:x}, status=0x{status_filter:x}, enumeration={enum_kind}) token {token}: {}",
        if fire { "reporting a connected gamepad" } else { "filters exclude the gamepad" }
    );
    if !fire {
        return S_OK;
    }
    LIVE_CALLBACK_TOKENS.lock().unwrap().push(token);
    let f: DeviceCallback = unsafe { std::mem::transmute::<*mut c_void, DeviceCallback>(cb) };
    let invoke = move |ctx: usize, device: usize| {
        if !LIVE_CALLBACK_TOKENS.lock().unwrap().contains(&token) {
            return;
        }
        unsafe { f(token, ctx as *mut c_void, device as *mut c_void, game_input_timestamp_us(), GAME_INPUT_PAD_STATUS, 0) };
    };
    unsafe { rec(this, "DeviceCallback(connected)") };
    if enum_kind == GAME_INPUT_BLOCKING_ENUMERATION {
        invoke(ctx as usize, device as usize);
    } else {
        // Keep the device alive for the thread; released after the callback returns.
        unsafe { proxy::com_add_ref(device) };
        let (c, d) = (ctx as usize, device as usize);
        let spawned = std::thread::Builder::new().name("hamlet-gameinput-enum".into()).spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            invoke(c, d);
            unsafe { proxy::com_release(d as *mut c_void) };
        });
        if spawned.is_err() {
            unsafe { proxy::com_release(device) };
        }
    }
    S_OK
}

/// 10 / 11 — `RegisterGuideButtonCallback` / `RegisterKeyboardLayoutCallback(device, context,
/// callback, token*)`: accepted, never fire.
unsafe extern "system" fn gi_register_other_callback(
    this: *mut c_void,
    _dev: *mut c_void,
    _ctx: *mut c_void,
    _cb: *mut c_void,
    out_token: *mut u64,
) -> HResult {
    unsafe { rec(this, "RegisterGuideOrKeyboardLayoutCallback") };
    if proxy::plausible_ptr(out_token) {
        unsafe { *out_token = next_token(this) };
    }
    S_OK
}

/// 12 — `StopCallback(token)`.
unsafe extern "system" fn gi_stop_callback(this: *mut c_void, token: u64) {
    unsafe { rec(this, "StopCallback") };
    LIVE_CALLBACK_TOKENS.lock().unwrap().retain(|t| *t != token);
}

/// 13 — `UnregisterCallback(token, timeoutInMicroseconds) -> bool`.
unsafe extern "system" fn gi_unregister_callback(this: *mut c_void, token: u64, _timeout_us: u64) -> bool {
    unsafe { rec(this, "UnregisterCallback") };
    LIVE_CALLBACK_TOKENS.lock().unwrap().retain(|t| *t != token);
    true
}

/// 15 — `CreateAggregateDevice(inputKind, device**)`: the gamepad itself.
unsafe extern "system" fn gi_create_aggregate_device(this: *mut c_void, _kind: u32, out: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "CreateAggregateDevice") };
    if !proxy::plausible_ptr(out) {
        return E_INVALIDARG;
    }
    let d = unsafe { gi_device(this) };
    unsafe {
        proxy::com_add_ref(d);
        *out = d;
    }
    S_OK
}

/// 16..=19 — `FindDeviceFromId / FromObject / FromPlatformHandle / FromPlatformString(value,
/// device**)`: no lookup by external identity (`*device = null`, `E_NOTIMPL`).
unsafe extern "system" fn gi_find_device(this: *mut c_void, _value: usize, out: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "FindDevice") };
    unsafe { proxy::null_out(out) };
    E_NOTIMPL
}

/// 20 — `EnableOemDeviceSupport(vendorId, productId, interfaceNumber, collectionNumber)`.
unsafe extern "system" fn gi_enable_oem_device_support(this: *mut c_void) -> HResult {
    unsafe { rec(this, "EnableOemDeviceSupport") };
    S_OK
}

/// 21 — `SetFocusPolicy(policy)`.
unsafe extern "system" fn gi_set_focus_policy(this: *mut c_void, _policy: u32) {
    unsafe { rec(this, "SetFocusPolicy") };
}

// ---------------------------------------------------------------------------------------------
// IGameInputDevice (22 slots) — Hamlet's one gamepad
// ---------------------------------------------------------------------------------------------

define_fallback!(gi_device_unimpl_slot, gi_device_named_slot, iface::GAME_INPUT_DEVICE);

/// 3 — `GetDeviceInfo() -> const GameInputDeviceInfo*` (lives as long as the device).
unsafe extern "system" fn gid_get_device_info(this: *mut c_void) -> *const u8 {
    unsafe { rec(this, "GetDeviceInfo") };
    match unsafe { svc(this) } {
        ServiceState::GameInputDevice { info } => info.info.as_ptr(),
        _ => std::ptr::null(),
    }
}

/// 4 — `GetDeviceStatus()`.
unsafe extern "system" fn gid_get_device_status(this: *mut c_void) -> u32 {
    unsafe { rec(this, "GetDeviceStatus") };
    GAME_INPUT_PAD_STATUS
}

/// 5 — `GetBatteryState(GameInputBatteryState*)`: 5 dwords, all zero (unknown / wired).
unsafe extern "system" fn gid_get_battery_state(this: *mut c_void, out: *mut u32) {
    unsafe { rec(this, "GetBatteryState") };
    if proxy::plausible_ptr(out) {
        unsafe { std::ptr::write_bytes(out, 0, 5) };
    }
}

/// 7 — `IsForceFeedbackMotorPoweredOn(motorIndex) -> bool`.
unsafe extern "system" fn gid_is_ff_motor_powered_on(this: *mut c_void, _motor: u32) -> bool {
    unsafe { rec(this, "IsForceFeedbackMotorPoweredOn") };
    false
}

/// 10 / 11 / 12 — `SetRumbleState(params*)`, `SetInputSynchronizationState(bool)`,
/// `SendInputSynchronizationHint()`: accepted, no effect.
unsafe extern "system" fn gid_void_setter(this: *mut c_void, _arg: usize) {
    unsafe { rec(this, "SetRumbleOrSynchronization") };
}

pub static GAME_INPUT_DEVICE_VTBL: RawVtbl<24> = {
    let mut t = fallback_slots!(gi_device_unimpl_slot, 24);
    proxy::fill_unknown(&mut t);
    t[3] = gid_get_device_info as *const ();
    t[4] = gid_get_device_status as *const ();
    t[5] = gid_get_battery_state as *const ();
    t[6] = gi_device_named_slot::<6> as *const ();
    t[7] = gid_is_ff_motor_powered_on as *const ();
    t[8] = gid_void_setter as *const ();
    t[10] = gid_void_setter as *const ();
    t[11] = gid_void_setter as *const ();
    t[12] = gid_void_setter as *const ();
    t[13] = gid_void_setter as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// IGameInputReading (25 slots) — one snapshot of the gamepad
// ---------------------------------------------------------------------------------------------

define_fallback!(gi_reading_unimpl_slot, gi_reading_named_slot, iface::GAME_INPUT_READING);

unsafe fn reading_state<'a>(this: *mut c_void) -> Option<(u32, u64, u64, &'a crate::input::GamepadState, usize)> {
    match unsafe { svc(this) } {
        ServiceState::GameInputReading { kind, sequence, timestamp, pad, device } => Some((*kind, *sequence, *timestamp, pad, *device)),
        _ => None,
    }
}

/// 3 — `GetInputKind()`.
unsafe extern "system" fn gir_get_input_kind(this: *mut c_void) -> u32 {
    unsafe { rec(this, "GetInputKind") };
    unsafe { reading_state(this) }.map_or(0, |r| r.0)
}

/// 4 — `GetSequenceNumber(inputKind)`.
unsafe extern "system" fn gir_get_sequence_number(this: *mut c_void, _kind: u32) -> u64 {
    unsafe { rec(this, "GetSequenceNumber") };
    unsafe { reading_state(this) }.map_or(0, |r| r.1)
}

/// 5 — `GetTimestamp()`.
unsafe extern "system" fn gir_get_timestamp(this: *mut c_void) -> u64 {
    unsafe { rec(this, "GetTimestamp") };
    unsafe { reading_state(this) }.map_or(0, |r| r.2)
}

/// 6 — `GetDevice(IGameInputDevice**)`: AddRef'd.
unsafe extern "system" fn gir_get_device(this: *mut c_void, out: *mut *mut c_void) {
    unsafe { rec(this, "GetDevice") };
    if !proxy::plausible_ptr(out) {
        return;
    }
    let d = unsafe { reading_state(this) }.map_or(0, |r| r.4) as *mut c_void;
    unsafe {
        proxy::com_add_ref(d);
        *out = d;
    }
}

/// 7 — `GetRawReport(IGameInputRawDeviceReport**) -> bool`: none.
unsafe extern "system" fn gir_get_raw_report(this: *mut c_void, out: *mut *mut c_void) -> bool {
    unsafe { rec(this, "GetRawReport") };
    if proxy::plausible_ptr(out) {
        unsafe { *out = std::ptr::null_mut() };
    }
    false
}

/// Count / state queries Hamlet's gamepad has nothing for (axis, button, switch, key,
/// touch counts and states): 0 / false.
unsafe extern "system" fn gir_zero(this: *mut c_void) -> u32 {
    unsafe { rec(this, "EmptyStateQuery") };
    0
}

/// 22 — `GetGamepadState(GameInputGamepadState*) -> bool`.
unsafe extern "system" fn gir_get_gamepad_state(this: *mut c_void, out: *mut crate::input::GamepadState) -> bool {
    unsafe { rec(this, "GetGamepadState") };
    let Some(r) = (unsafe { reading_state(this) }) else { return false };
    if !proxy::plausible_ptr(out) {
        return false;
    }
    unsafe { *out = *r.3 };
    true
}

/// 24 — `GetUiNavigationState(GameInputUiNavigationState*) -> bool`.
unsafe extern "system" fn gir_get_ui_navigation_state(this: *mut c_void, out: *mut u32) -> bool {
    unsafe { rec(this, "GetUiNavigationState") };
    let Some(r) = (unsafe { reading_state(this) }) else { return false };
    if !proxy::plausible_ptr(out) {
        return false;
    }
    unsafe { *out = r.3.ui_navigation() };
    true
}

pub static GAME_INPUT_READING_VTBL: RawVtbl<25> = {
    let mut t = fallback_slots!(gi_reading_unimpl_slot, 25);
    proxy::fill_unknown(&mut t);
    t[3] = gir_get_input_kind as *const ();
    t[4] = gir_get_sequence_number as *const ();
    t[5] = gir_get_timestamp as *const ();
    t[6] = gir_get_device as *const ();
    t[7] = gir_get_raw_report as *const ();
    // 8..=21: controller axis/button/switch, key, mouse, touch, motion, arcade, flight.
    let mut s = 8;
    while s <= 21 {
        t[s] = gir_zero as *const ();
        s += 1;
    }
    t[22] = gir_get_gamepad_state as *const ();
    t[23] = gir_zero as *const ();
    t[24] = gir_get_ui_navigation_state as *const ();
    RawVtbl(t)
};

unsafe extern "system" fn gi_create_dispatcher(this: *mut c_void, out_dispatcher: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "CreateDispatcher") };
    let disp = unsafe { rt(this) }.create_generic_com("IGameInputDispatcher");
    unsafe { proxy::hand_out(disp, out_dispatcher) }
}

pub static GAME_INPUT_VTBL: RawVtbl<24> = {
    let mut t = fallback_slots!(game_input_unimpl_slot, 24);
    proxy::fill_unknown(&mut t);
    t[3] = gi_get_current_timestamp as *const ();
    t[4] = gi_get_current_reading as *const ();
    t[5] = gi_get_next_reading as *const ();
    t[6] = gi_get_previous_reading as *const ();
    t[7] = gi_get_temporal_reading as *const ();
    t[8] = gi_register_reading_callback as *const ();
    t[9] = gi_register_device_callback as *const ();
    t[10] = gi_register_other_callback as *const ();
    t[11] = gi_register_other_callback as *const ();
    t[12] = gi_stop_callback as *const ();
    t[13] = gi_unregister_callback as *const ();
    t[14] = gi_create_dispatcher as *const ();
    t[15] = gi_create_aggregate_device as *const ();
    t[16] = gi_find_device as *const ();
    t[17] = gi_find_device as *const ();
    t[18] = gi_find_device as *const ();
    t[19] = gi_find_device as *const ();
    t[20] = gi_enable_oem_device_support as *const ();
    t[21] = gi_set_focus_policy as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// Ray-tracing acceleration-structure prebuild sizes (host-side estimate)
// ---------------------------------------------------------------------------------------------

pub const RAYTRACING_AS_TYPE_TOP_LEVEL: u32 = 0;
pub const RAYTRACING_AS_TYPE_BOTTOM_LEVEL: u32 = 1;
pub const RAYTRACING_BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
pub const ELEMENTS_LAYOUT_ARRAY_OF_POINTERS: u32 = 1;
pub const RAYTRACING_GEOMETRY_TYPE_TRIANGLES: u32 = 0;
pub const RAYTRACING_AS_BYTE_ALIGNMENT: u64 = 256;
/// `sizeof(D3D12_RAYTRACING_GEOMETRY_DESC)` on x64.
pub const GEOMETRY_DESC_SIZE: usize = 56;

/// Count primitives in one `D3D12_RAYTRACING_GEOMETRY_DESC`.
///
/// # Safety
/// `g` must be readable for [`GEOMETRY_DESC_SIZE`] bytes.
unsafe fn geometry_primitives(g: *const u8) -> u64 {
    unsafe {
        let ty = (g as *const u32).read_unaligned();
        if ty == RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            // Triangles desc at +8: Transform3x4 u64, IndexFormat u32, VertexFormat u32,
            // IndexCount u32, VertexCount u32, ...
            let index_format = (g.add(16) as *const u32).read_unaligned();
            let index_count = (g.add(24) as *const u32).read_unaligned();
            let vertex_count = (g.add(28) as *const u32).read_unaligned();
            (if index_format != 0 { index_count } else { vertex_count } / 3) as u64
        } else {
            // AABBs desc at +8: AABBCount u64.
            (g.add(8) as *const u64).read_unaligned()
        }
    }
}

/// Conservative RDNA 2 BVH4 prebuild sizes for `inputs` (Phase 3M-15A B2).
///
/// Accounts for the 64-byte header, parent pointer table (`[0x40..nodes_off)`), worst-case
/// 128-byte Box32 interior nodes, and 128-byte Instance nodes (TLAS) or 64-byte Triangle leaf
/// nodes (BLAS, 1 triangle per leaf worst case), with conservative headroom so Phase 3M-15B's
/// TLAS and dynamic BLAS builders can never overflow caller allocations.
///
/// # Safety
/// `inputs` must point to a readable inputs struct whose descriptor array is readable.
pub unsafe fn raytracing_prebuild_info(inputs: &BuildRaytracingInputsPrefix) -> RaytracingPrebuildInfo {
    let align = |v: u64| v.div_ceil(RAYTRACING_AS_BYTE_ALIGNMENT) * RAYTRACING_AS_BYTE_ALIGNMENT;
    let allow_update = inputs.flags & RAYTRACING_BUILD_FLAG_ALLOW_UPDATE != 0;

    if inputs.as_type == RAYTRACING_AS_TYPE_TOP_LEVEL {
        let instances = inputs.num_descs.min(1 << 24) as u64;
        // Header (64 B) + parent table (16 B/inst) + worst-case Box32 interior (128 B/inst)
        // + 128 B Instance nodes + 512 B headroom = 512 + 288 * N.
        let result = align(512u64.saturating_add(instances.saturating_mul(288)));
        let scratch = align(512u64.saturating_add(instances.saturating_mul(128)));
        let update = if allow_update { scratch } else { 0 };
        return RaytracingPrebuildInfo {
            result_data_max_size_in_bytes: result,
            scratch_data_size_in_bytes: scratch,
            update_scratch_data_size_in_bytes: update,
        };
    }

    let n = inputs.num_descs.min(1 << 24) as usize;
    let prims: u64 = if inputs.p_descs.is_null() {
        n as u64
    } else {
        let mut total = 0u64;
        for i in 0..n {
            let g = unsafe {
                if inputs.descs_layout == ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
                    crate::sys::try_read((inputs.p_descs as usize).wrapping_add(i * 8), 8)
                        .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as *const u8)
                        .unwrap_or(std::ptr::null())
                } else {
                    (inputs.p_descs as *const u8).add(i * GEOMETRY_DESC_SIZE)
                }
            };
            if !g.is_null() && crate::sys::try_read(g as usize, GEOMETRY_DESC_SIZE).is_some() {
                total = total.saturating_add(unsafe { geometry_primitives(g) });
            }
        }
        total
    };
    // Header (64 B) + parent table (12 B/prim) + worst-case unpaired Triangle leaves (64 B/prim)
    // + worst-case Box32 interior nodes (128 B/prim) + 512 B headroom = 512 + 208 * P.
    let result = align(512u64.saturating_add(prims.saturating_mul(208)));
    let scratch = align(512u64.saturating_add(prims.saturating_mul(64)));
    let update = if allow_update {
        align(512u64.saturating_add(prims.saturating_mul(32)))
    } else {
        0
    };
    RaytracingPrebuildInfo {
        result_data_max_size_in_bytes: result,
        scratch_data_size_in_bytes: scratch,
        update_scratch_data_size_in_bytes: update,
    }
}

#[cfg(test)]
mod batch1a_ds_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static FAKE_PAGE_VA: AtomicU64 = AtomicU64::new(0);

    fn fake_write(_page: u64, _off: usize, _data: &[u8]) -> bool {
        true
    }
    fn fake_read(_page: u64, _off: usize, _out: &mut [u8]) -> bool {
        true
    }
    fn fake_page_va(page: u64) -> Option<u64> {
        (page == 0x42).then(|| FAKE_PAGE_VA.load(Ordering::Relaxed))
    }

    #[test]
    fn ds_pages_destination_marks_mapped_textures_dirty() {
        let rt = D3D12XRuntime::new(false, None).expect("runtime");
        let pool_va = 0x5_0000_0000u64;
        let tex_va = 0x6_0000_0000u64;
        FAKE_PAGE_VA.store(pool_va, Ordering::Relaxed);
        set_physical_page_accessor(Some(PhysicalPageAccessor { write: fake_write, read: fake_read }));
        set_physical_page_va_lookup(Some(fake_page_va));

        rt.texsrc.record_mapping(tex_va, 1, Some(pool_va), false);
        let desc = crate::com::ResourceDesc {
            dimension: crate::com::RESOURCE_DIMENSION_TEXTURE2D,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: crate::com::SampleDesc { count: 1, quality: 0 },
            ..Default::default()
        };
        let mut t = crate::device::sampled_texture(99, None, &desc, None, tex_va, PHYSICAL_PAGE_BYTES as u64).expect("sampled_texture");
        t.pages = true;
        t.skip = u32::MAX;
        t.dirty = false;
        rt.gpu.track_sampled(t);

        let src_buf = [0xABu8; 64];
        let page_arr = [0x42u64; 1];
        let req = DsRequest::Transfer {
            src: DsSource::Memory(src_buf.as_ptr() as usize),
            size: src_buf.len() as u32,
            dst: DsDestination::Pages { array: page_arr.as_ptr() as usize, offset: 0 },
            dst_size: src_buf.len() as u32,
            transform: DsTransform::Copy,
            options: 0,
            page_lists: Vec::new(),
        };
        let done = unsafe { execute_request(&rt, &req) }.expect("DsDestination::Pages copy");
        assert_eq!(done.written, 64);

        let (dirty, skip) = rt.gpu.with_sampled(|s| {
            let t = s.by_key.get(&99).expect("tracked");
            (t.dirty, t.skip)
        });
        assert!(dirty, "DsDestination::Pages must mark mapped paged texture dirty");
        assert_eq!(skip, 0, "dirty mark must clear parked skip counter");

        set_physical_page_va_lookup(None);
        set_physical_page_accessor(None);
    }

    #[test]
    fn ds_partition_chains_splits_distant_same_size_compressed_chunks() {
        let mk = |file: usize, off: u64, size: u32, dst: usize, transform: DsTransform| DsRequest::Transfer {
            src: DsSource::File { file, offset: off },
            size,
            dst: DsDestination::Memory(dst),
            dst_size: 0x10000,
            transform,
            options: 1,
            page_lists: Vec::new(),
        };
        // Same (file=7, size=0x4000) BCPack chunks: 0 & 1 are 64 KiB apart (same split chunk -> chained),
        // while 2 is 64 MiB further (> BCPACK_SPLIT_MAX) -> must run in an independent chain.
        // Same (file=8, size=0x4000) Zlib chunks: 3 & 4 are 1 MiB apart (<= CHUNK_MAX_OUT -> chained),
        // while 5 is 64 MiB further (> CHUNK_MAX_OUT) -> independent chain.
        let batch = vec![
            mk(7, 0x0000_0000, 0x4000, 0x1000_0000, DsTransform::BcPack { mode: 7 }),
            mk(7, 0x0001_0000, 0x4000, 0x1001_0000, DsTransform::BcPack { mode: 7 }),
            mk(7, 0x0400_0000, 0x4000, 0x1002_0000, DsTransform::BcPack { mode: 7 }),
            mk(8, 0x0000_0000, 0x4000, 0x2000_0000, DsTransform::Zlib),
            mk(8, 0x0010_0000, 0x4000, 0x2001_0000, DsTransform::Zlib),
            mk(8, 0x0400_0000, 0x4000, 0x2002_0000, DsTransform::Zlib),
        ];
        let chains = partition_ds_chains(&batch, false).unwrap();
        assert_eq!(chains.len(), 4, "distant same-size compressed chunks should not serialize: {chains:?}");
        assert!(chains.contains(&vec![0, 1]));
        assert!(chains.contains(&vec![2]));
        assert!(chains.contains(&vec![3, 4]));
        assert!(chains.contains(&vec![5]));
    }

    #[cfg(windows)]
    #[test]
    fn ds_overlapped_concurrent_reads_return_exact_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hamlet_ds_ov_test_{}.bin", std::process::id()));
        let total = 256 * 1024usize;
        let data: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8).collect();
        std::fs::write(&path, &data).expect("write temp file");
        let ov = open_overlapped_file(&path).expect("open overlapped handle");
        let ov_arc = std::sync::Arc::new(ov);
        let data_ref = &data;
        std::thread::scope(|s| {
            for t in 0..8usize {
                let f = std::sync::Arc::clone(&ov_arc);
                s.spawn(move || {
                    let mut buf = vec![0u8; 8192];
                    for round in 0..32usize {
                        let off = ((t * 7 + round * 13) * 4096) % (total - buf.len());
                        read_overlapped_exact(&f, off as u64, &mut buf).expect("overlapped read");
                        assert_eq!(&buf[..], &data_ref[off..off + buf.len()]);
                    }
                });
            }
        });
        drop(ov_arc);
        let _ = std::fs::remove_file(&path);
    }

    /// Differential multi-threaded stress test verifying whether an external `BCPack.dll`
    /// (`HAMLET_BCPACK_DLL`) is safe for concurrent 8-thread `BCPackDecompress` without a mutex.
    #[test]
    #[ignore = "requires HAMLET_BCPACK_DLL exporting BCPackCompress and BCPackDecompress"]
    fn bcpack_dll_parallel_8_threads_matches_single_threaded() {
        let path = std::env::var_os("HAMLET_BCPACK_DLL")
            .filter(|p| !p.is_empty())
            .expect("set HAMLET_BCPACK_DLL to run this differential stress test");
        let dec = BcPackDecoder::load(&path).expect("HAMLET_BCPACK_DLL exports BCPackDecompress");
        type CompressFn = unsafe extern "C" fn(usize, *mut usize, *mut u8, usize, *const u8, usize) -> i32;
        let addr = sys::load_library_symbol(&path, b"BCPackCompress\0")
            .expect("HAMLET_BCPACK_DLL exports BCPackCompress");
        let compress = unsafe { std::mem::transmute::<usize, CompressFn>(addr) };

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        struct Case {
            mode: u8,
            packed: Vec<u8>,
            packed_len: usize,
            golden_full: Vec<u8>,
            golden_prefix: Vec<u8>,
        }

        let mut cases: Vec<Case> = Vec::new();
        for mode in [1u8, 2, 3, 4, 5, 6, 7] {
            let base = bcpack_fill_block(mode);
            let blk_len = base.len();
            let plain_len = 64 * 1024usize;
            let mut plain = Vec::with_capacity(plain_len);
            while plain.len() < plain_len {
                let mut b = base.clone();
                if mode <= 5 {
                    let idx = (next() as usize) % blk_len;
                    b[idx] ^= (next() & 0x3F) as u8;
                } else if mode == 7 {
                    // Keep mode-6 bit (bit 6 = 1, bits 0..6 = 0) intact and perturb endpoint/index bytes.
                    let idx = 1 + ((next() as usize) % (blk_len - 1));
                    b[idx] ^= (next() & 0x0F) as u8;
                }
                plain.extend_from_slice(&b);
            }
            let mut packed = vec![0u8; plain.len() * 2 + BCPACK_SLACK];
            let mut packed_len = 0usize;
            let hr = unsafe {
                compress(
                    mode as usize,
                    &mut packed_len,
                    packed.as_mut_ptr(),
                    plain.len() * 2,
                    plain.as_ptr(),
                    plain.len(),
                )
            };
            if hr < 0 || packed_len == 0 {
                continue;
            }
            packed.truncate(packed_len + BCPACK_SLACK);
            packed[packed_len..].fill(0);

            // Single-threaded golden full + prefix decodes.
            let mut golden_full = vec![0u8; plain_len];
            let hr_full = unsafe {
                (dec.decompress)(
                    mode as usize,
                    golden_full.as_mut_ptr(),
                    golden_full.len(),
                    packed.as_ptr(),
                    packed_len,
                )
            };
            assert!(hr_full >= 0, "single-thread full decode failed for mode {mode}: hr={hr_full:#x}");
            assert_eq!(golden_full, plain, "single-thread round-trip mismatch for mode {mode}");

            let mut golden_prefix = vec![0u8; 16 * 1024];
            let hr_pre = unsafe {
                (dec.decompress)(
                    mode as usize,
                    golden_prefix.as_mut_ptr(),
                    golden_prefix.len(),
                    packed.as_ptr(),
                    packed_len,
                )
            };
            assert!(hr_pre >= 0, "single-thread prefix decode failed for mode {mode}: hr={hr_pre:#x}");
            assert_eq!(&golden_prefix[..], &plain[..golden_prefix.len()]);

            cases.push(Case { mode, packed, packed_len, golden_full, golden_prefix });
        }
        assert!(!cases.is_empty(), "expected at least one BC mode to compress cleanly");

        let dec_fn = dec.decompress;
        let cases_ref = &cases;
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for tid in 0..8usize {
                let start_ref = &start;
                s.spawn(move || {
                    let mut out_full = vec![0u8; 64 * 1024];
                    let mut out_pre = vec![0u8; 16 * 1024];
                    start_ref.wait();
                    for iter in 0..64usize {
                        let c = &cases_ref[(tid + iter) % cases_ref.len()];
                        out_full.fill(0xCD);
                        let hr = unsafe {
                            dec_fn(
                                c.mode as usize,
                                out_full.as_mut_ptr(),
                                out_full.len(),
                                c.packed.as_ptr(),
                                c.packed_len,
                            )
                        };
                        assert!(hr >= 0, "thread {tid} iter {iter} mode {} failed: hr={hr:#x}", c.mode);
                        assert_eq!(out_full, c.golden_full, "thread {tid} iter {iter} mode {} full mismatch", c.mode);

                        out_pre.fill(0xEF);
                        let hr2 = unsafe {
                            dec_fn(
                                c.mode as usize,
                                out_pre.as_mut_ptr(),
                                out_pre.len(),
                                c.packed.as_ptr(),
                                c.packed_len,
                            )
                        };
                        assert!(hr2 >= 0, "thread {tid} iter {iter} mode {} prefix failed: hr={hr2:#x}", c.mode);
                        assert_eq!(out_pre, c.golden_prefix, "thread {tid} iter {iter} mode {} prefix mismatch", c.mode);
                    }
                });
            }
        });
    }
}
