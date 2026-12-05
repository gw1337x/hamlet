//! Clean-room Xbox Series X|S DXGI display/adapter proxies (`IDXGIDevice`, `IDXGIAdapter`,
//! `IDXGIOutput`, `IDXGIFactory`) returned when the title `QueryInterface`s `ID3D12Device`
//! for `IDXGIDevice` during display initialization.

use crate::com::*;
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, hand_out, iface, null_out, obj, rec, rt};
use crate::D3D12XRuntime;
use std::ffi::c_void;

pub const IID_IDXGI_DEVICE: Guid = Guid {
    data1: 0x54ec_77fa,
    data2: 0x1377,
    data3: 0x44e6,
    data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
};
pub const IID_IDXGI_DEVICE1: Guid = Guid {
    data1: 0x77db_970f,
    data2: 0x6276,
    data3: 0x48ba,
    data4: [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
};
pub const IID_IDXGI_DEVICE2: Guid = Guid {
    data1: 0x0500_8617,
    data2: 0xfbfd,
    data3: 0x4051,
    data4: [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
};

pub fn is_dxgi_device_iid(g: &Guid) -> bool {
    *g == IID_IDXGI_DEVICE || *g == IID_IDXGI_DEVICE1 || *g == IID_IDXGI_DEVICE2
}

/// `DXGI_RATIONAL` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DxgiRational {
    pub numerator: u32,
    pub denominator: u32,
}

/// `DXGI_MODE_DESC` (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DxgiModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh_rate: DxgiRational,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

/// `DXGI_OUTPUT_DESC` (96 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiOutputDesc {
    pub device_name: [u16; 32],
    pub desktop_coords: [i32; 4], // left, top, right, bottom
    pub attached_to_desktop: i32,
    pub rotation: u32,
    pub monitor: usize,
}

/// `DXGI_ADAPTER_DESC` / `DXGI_ADAPTER_DESC1` prefix (304 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiAdapterDesc1 {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: usize,
    pub dedicated_system_memory: usize,
    pub shared_system_memory: usize,
    pub adapter_luid: [u32; 2],
    pub flags: u32,
}

impl D3D12XRuntime {
    pub(crate) fn create_dxgi_device(&self, device: *mut c_void) -> *mut c_void {
        self.new_proxy(
            iface::GENERIC_UNKNOWN,
            "IDXGIDevice",
            DXGI_DEVICE_VTBL.as_ptr(),
            device,
            ProxyState::None,
        )
    }

    pub(crate) fn create_dxgi_adapter(&self, device: *mut c_void) -> *mut c_void {
        self.new_proxy(
            iface::GENERIC_UNKNOWN,
            "IDXGIAdapter",
            DXGI_ADAPTER_VTBL.as_ptr(),
            device,
            ProxyState::None,
        )
    }

    pub(crate) fn create_dxgi_output(&self, device: *mut c_void) -> *mut c_void {
        self.new_proxy(
            iface::GENERIC_UNKNOWN,
            "IDXGIOutput",
            DXGI_OUTPUT_VTBL.as_ptr(),
            device,
            ProxyState::None,
        )
    }

    pub(crate) fn create_dxgi_factory(&self, device: *mut c_void) -> *mut c_void {
        self.new_proxy(
            iface::GENERIC_UNKNOWN,
            "IDXGIFactory",
            DXGI_FACTORY_VTBL.as_ptr(),
            device,
            ProxyState::None,
        )
    }
}

define_fallback!(dxgi_unimpl_slot, dxgi_named_slot, iface::GENERIC_UNKNOWN);

// --- IDXGIDevice (17 slots) ---
unsafe extern "system" fn dxgi_dev_get_parent(
    this: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "GetParent") };
    let a = unsafe { rt(this).create_dxgi_adapter(obj(this).device) };
    unsafe { hand_out(a, ppv) }
}

unsafe extern "system" fn dxgi_dev_get_adapter(this: *mut c_void, ppv: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "GetAdapter") };
    let a = unsafe { rt(this).create_dxgi_adapter(obj(this).device) };
    unsafe { hand_out(a, ppv) }
}

pub static DXGI_DEVICE_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(dxgi_unimpl_slot, 17);
    proxy::fill_unknown(&mut t);
    t[6] = dxgi_dev_get_parent as *const ();
    t[7] = dxgi_dev_get_adapter as *const ();
    RawVtbl(t)
};

// --- IDXGIAdapter (17 slots) ---
unsafe extern "system" fn dxgi_adapter_get_parent(
    this: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "GetParent") };
    let f = unsafe { rt(this).create_dxgi_factory(obj(this).device) };
    unsafe { hand_out(f, ppv) }
}

unsafe extern "system" fn dxgi_adapter_enum_outputs(
    this: *mut c_void,
    output_idx: u32,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "EnumOutputs") };
    if output_idx > 0 {
        unsafe { null_out(ppv) };
        return DXGI_ERROR_NOT_FOUND;
    }
    let o = unsafe { rt(this).create_dxgi_output(obj(this).device) };
    unsafe { hand_out(o, ppv) }
}

fn fill_adapter_desc(out: *mut DxgiAdapterDesc1, write_flags: bool) {
    if out.is_null() {
        return;
    }
    let mut desc = DxgiAdapterDesc1 {
        description: [0u16; 128],
        vendor_id: 0x1002,
        device_id: 0x747E,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 16usize << 30,
        dedicated_system_memory: 0,
        shared_system_memory: 16usize << 30,
        adapter_luid: [0x4C4D_4148, 1],
        flags: 0,
    };
    for (i, u) in "Hamlet AMD Radeon RX 7800 XT".encode_utf16().enumerate() {
        desc.description[i] = u;
    }
    unsafe {
        if write_flags {
            *out = desc;
        } else {
            // DXGI_ADAPTER_DESC has no trailing flags u32 (size 296 vs 304).
            std::ptr::copy_nonoverlapping(&desc as *const _ as *const u8, out as *mut u8, 296);
        }
    }
}

unsafe extern "system" fn dxgi_adapter_get_desc(this: *mut c_void, out: *mut DxgiAdapterDesc1) -> HResult {
    unsafe { rec(this, "GetDesc") };
    fill_adapter_desc(out, false);
    S_OK
}

unsafe extern "system" fn dxgi_adapter_get_desc1(this: *mut c_void, out: *mut DxgiAdapterDesc1) -> HResult {
    unsafe { rec(this, "GetDesc1") };
    fill_adapter_desc(out, true);
    S_OK
}

pub static DXGI_ADAPTER_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(dxgi_unimpl_slot, 17);
    proxy::fill_unknown(&mut t);
    t[6] = dxgi_adapter_get_parent as *const ();
    t[7] = dxgi_adapter_enum_outputs as *const ();
    t[8] = dxgi_adapter_get_desc as *const ();
    t[10] = dxgi_adapter_get_desc1 as *const ();
    t[11] = dxgi_adapter_get_desc1 as *const ();
    RawVtbl(t)
};

// --- IDXGIOutput (24 slots) ---
unsafe extern "system" fn dxgi_output_get_desc(this: *mut c_void, out: *mut DxgiOutputDesc) -> HResult {
    unsafe { rec(this, "GetDesc") };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut desc = DxgiOutputDesc {
        device_name: [0u16; 32],
        desktop_coords: [0, 0, 1920, 1080],
        attached_to_desktop: 1,
        rotation: 1, // DXGI_MODE_ROTATION_IDENTITY
        monitor: 0x0001_0001,
    };
    for (i, u) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
        desc.device_name[i] = u;
    }
    unsafe { *out = desc };
    S_OK
}

unsafe extern "system" fn dxgi_output_get_display_mode_list(
    this: *mut c_void,
    format: u32,
    _flags: u32,
    p_num: *mut u32,
    p_desc: *mut DxgiModeDesc,
) -> HResult {
    unsafe { rec(this, "GetDisplayModeList") };
    if p_num.is_null() {
        return E_INVALIDARG;
    }
    let fmt = if format == 0 { 28 } else { format };
    let modes = [
        DxgiModeDesc {
            width: 1920,
            height: 1080,
            refresh_rate: DxgiRational { numerator: 60, denominator: 1 },
            format: fmt,
            scanline_ordering: 1,
            scaling: 0,
        },
        DxgiModeDesc {
            width: 3840,
            height: 2160,
            refresh_rate: DxgiRational { numerator: 60, denominator: 1 },
            format: fmt,
            scanline_ordering: 1,
            scaling: 0,
        },
    ];
    if p_desc.is_null() {
        unsafe { *p_num = modes.len() as u32 };
        return S_OK;
    }
    let cap = unsafe { *p_num } as usize;
    let n = cap.min(modes.len());
    for (i, m) in modes.iter().take(n).enumerate() {
        unsafe { *p_desc.add(i) = *m };
    }
    unsafe { *p_num = n as u32 };
    S_OK
}

unsafe extern "system" fn dxgi_output_find_closest_mode(
    this: *mut c_void,
    p_req: *const DxgiModeDesc,
    p_out: *mut DxgiModeDesc,
    _dev: *mut c_void,
) -> HResult {
    unsafe { rec(this, "FindClosestMatchingMode") };
    if p_out.is_null() {
        return E_INVALIDARG;
    }
    let mut m = if p_req.is_null() {
        DxgiModeDesc::default()
    } else {
        unsafe { *p_req }
    };
    if m.width == 0 {
        m.width = 1920;
    }
    if m.height == 0 {
        m.height = 1080;
    }
    if m.refresh_rate.denominator == 0 {
        m.refresh_rate = DxgiRational { numerator: 60, denominator: 1 };
    }
    if m.format == 0 {
        m.format = 28;
    }
    unsafe { *p_out = m };
    S_OK
}

unsafe extern "system" fn dxgi_output_wait_for_vblank(this: *mut c_void) -> HResult {
    unsafe { rec(this, "WaitForVBlank") };
    S_OK
}

unsafe extern "system" fn dxgi_output_get_refresh_rate(this: *mut c_void, out: *mut f32) -> HResult {
    unsafe { rec(this, "GetRefreshRate") };
    if !out.is_null() {
        unsafe { *out = 60.0 };
    }
    S_OK
}

unsafe extern "system" fn dxgi_output_get_aspect_ratio(
    this: *mut c_void,
    p_x: *mut u32,
    p_y: *mut u32,
) -> HResult {
    unsafe { rec(this, "GetAspectRatio") };
    if !p_x.is_null() {
        unsafe { *p_x = 16 };
    }
    if !p_y.is_null() {
        unsafe { *p_y = 9 };
    }
    S_OK
}

pub static DXGI_OUTPUT_VTBL: RawVtbl<24> = {
    let mut t = fallback_slots!(dxgi_unimpl_slot, 24);
    proxy::fill_unknown(&mut t);
    t[7] = dxgi_output_get_desc as *const ();
    t[8] = dxgi_output_get_display_mode_list as *const ();
    t[9] = dxgi_output_find_closest_mode as *const ();
    t[10] = dxgi_output_wait_for_vblank as *const ();
    t[19] = dxgi_output_get_refresh_rate as *const ();
    t[20] = dxgi_output_get_aspect_ratio as *const ();
    t[21] = dxgi_output_get_display_mode_list as *const (); // GetDisplayModeListX
    RawVtbl(t)
};

// --- IDXGIFactory (25 slots) ---
unsafe extern "system" fn dxgi_factory_enum_adapters(
    this: *mut c_void,
    idx: u32,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "EnumAdapters") };
    if idx > 0 {
        unsafe { null_out(ppv) };
        return DXGI_ERROR_NOT_FOUND;
    }
    let a = unsafe { rt(this).create_dxgi_adapter(obj(this).device) };
    unsafe { hand_out(a, ppv) }
}

pub static DXGI_FACTORY_VTBL: RawVtbl<25> = {
    let mut t = fallback_slots!(dxgi_unimpl_slot, 25);
    proxy::fill_unknown(&mut t);
    t[7] = dxgi_factory_enum_adapters as *const ();
    t[12] = dxgi_factory_enum_adapters as *const (); // EnumAdapters1
    RawVtbl(t)
};
