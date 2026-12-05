use crate::{callstats, dynload, net_offline, vfs, xgrt, xmem};
use hamlet_d3d12x::exports as d3d;
use hamlet_pe::{DllImports, ImportSymbol, PeImage};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CString, c_void};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

/// Classification of how an imported symbol is satisfied under Hamlet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ResolutionKind {
    HostPassThrough,
    HamletD3D12X,
    HamletGdkx,
    Unresolved,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportAuditReport {
    pub total_dlls: usize,
    pub total_symbols: usize,
    pub host_passthrough: usize,
    pub hamlet_d3d12x: usize,
    pub hamlet_gdkx: usize,
    pub unresolved: usize,
    pub per_dll: BTreeMap<String, DllAuditEntry>,
    pub unresolved_symbols: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DllAuditEntry {
    pub total: usize,
    pub host_passthrough: usize,
    pub hamlet_d3d12x: usize,
    pub hamlet_gdkx: usize,
    pub unresolved: usize,
}

/// Clean-room import resolver combining Windows 11 host pass-through with Hamlet D3D12.X / GDKX thunks.
pub struct ThunkRegistry {
    d3d12x_thunks: HashMap<String, usize>,
    gdkx_thunks: HashMap<String, usize>,
}

impl Default for ThunkRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ThunkRegistry {
    pub fn new() -> Self {
        let mut r = Self {
            d3d12x_thunks: HashMap::new(),
            gdkx_thunks: HashMap::new(),
        };
        r.register_default_stubs();
        r
    }

    /// Every Hamlet thunk is entered through a counting trampoline labelled `dll!symbol`, so
    /// the boot trace shows exactly which console imports the title called and how often.
    pub fn register_d3d12x(&mut self, dll_lower: &str, symbol: &str, addr: usize) {
        let key = format!("{dll_lower}!{symbol}");
        let entry = callstats::counted(&key, addr);
        self.d3d12x_thunks.insert(key, entry);
    }

    pub fn register_gdkx(&mut self, dll_lower: &str, symbol: &str, addr: usize) {
        let key = format!("{dll_lower}!{symbol}");
        let entry = callstats::counted(&key, addr);
        self.gdkx_thunks.insert(key, entry);
    }

    /// Register an argument-agnostic filler (returns 0 / nothing). Its call counter is labelled
    /// `dll!symbol [stub]` so unimplemented behaviour the title actually relies on stands out.
    fn register_stub(&mut self, d3d12x: bool, dll_lower: &str, symbol: &str, addr: usize) {
        let key = format!("{dll_lower}!{symbol}");
        let entry = callstats::counted(&format!("{key} [stub]"), addr);
        if d3d12x {
            self.d3d12x_thunks.insert(key, entry);
        } else {
            self.gdkx_thunks.insert(key, entry);
        }
    }

    fn register_default_stubs(&mut self) {
        // 1) d3d12_xs.dll / d3d12_x.dll / d3d12.dll -> real Hamlet D3D12.X COM frontend
        for dll in ["d3d12_xs.dll", "d3d12_x.dll", "d3d12.dll"] {
            self.register_d3d12x(dll, "D3D12CreateDevice", d3d::d3d12_create_device as *const () as usize);
            self.register_d3d12x(dll, "D3D12XCreateDevice", d3d::d3d12_xbox_create_device as *const () as usize);
            self.register_d3d12x(
                dll,
                "D3D12XboxCreateDevice",
                d3d::d3d12_xbox_create_device as *const () as usize,
            );
            self.register_d3d12x(
                dll,
                "D3D12ConfigureVirtualMemoryX",
                d3d::d3d12_configure_virtual_memory_x as *const () as usize,
            );
            self.register_d3d12x(
                dll,
                "D3D12SerializeRootSignature",
                d3d::d3d12_serialize_root_signature as *const () as usize,
            );
            self.register_d3d12x(
                dll,
                "D3D12SerializeVersionedRootSignature",
                d3d::d3d12_serialize_versioned_root_signature as *const () as usize,
            );
        }

        // 2) xg_xs.dll (texture micro-tiling computer -> Hamlet XG proxy)
        self.register_d3d12x(
            "xg_xs.dll",
            "XGCreateTextureComputer",
            d3d::xg_create_texture_computer as *const () as usize,
        );
        self.register_d3d12x(
            "xg_xs.dll",
            "XGSuggestSwizzleMode",
            d3d::xg_suggest_swizzle_mode as *const () as usize,
        );

        // 3) xboxbvhbuilder.dll (hardware RT BVH builder -> Hamlet prebuild estimator + stubs)
        // MSVC constructors return `this` in RAX; a stub returning 0 would hand the title null.
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
            d3d::bvh_builder_construct as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "??1XboxBvhBuilder@@QEAA@XZ",
            d3d::bvh_builder_destruct as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
            d3d::bvh_builder_build_batched_2x as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
            d3d::bvh_builder_copy_as as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
            d3d::bvh_builder_rehydrate_batched_2x as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
            d3d::bvh_builder_set_64bit_morton_codes as *const () as usize,
        );
        self.register_d3d12x(
            "xboxbvhbuilder.dll",
            "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
            d3d::bvh_builder_get_prebuild_info as *const () as usize,
        );

        // 4) amd_fidelityfx_loader_xbox.dll
        for sym in ["ffxCreateContext", "ffxDestroyContext", "ffxDispatch", "ffxQuery"] {
            self.register_stub(true, "amd_fidelityfx_loader_xbox.dll", sym, stub_return_ok as *const () as usize);
        }

        // 5) xmem.dll (real Xbox unified physical/virtual memory implementation in xmem.rs)
        self.register_gdkx("xmem.dll", "XMemAlloc", xmem::xmem_alloc as *const () as usize);
        self.register_gdkx("xmem.dll", "XMemAllocDefault", xmem::xmem_alloc as *const () as usize);
        self.register_gdkx("xmem.dll", "XMemFree", xmem::xmem_free as *const () as usize);
        self.register_gdkx("xmem.dll", "XMemFreeDefault", xmem::xmem_free as *const () as usize);
        self.register_gdkx(
            "xmem.dll",
            "XMemVirtualAlloc",
            xmem::xmem_virtual_alloc as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemAllocatePhysicalPages",
            xmem::xmem_allocate_physical_pages as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemFreePhysicalPages",
            xmem::xmem_free_physical_pages as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemMapPhysicalPages",
            xmem::xmem_map_physical_pages as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemMapPhysicalPagesScatter",
            xmem::xmem_map_physical_pages_scatter as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemTransferMemory",
            xmem::xmem_transfer_memory as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemGetWorkingSetStatistics",
            xmem::xmem_get_working_set_stats as *const () as usize,
        );
        self.register_gdkx(
            "xmem.dll",
            "XMemIsToolsMemAvailable",
            xmem::xmem_is_tools_mem_available as *const () as usize,
        );

        // 6) DirectStorage (xcrdapi.dll) & GameInput (gameinput.dll) -> real Hamlet COM proxies
        self.register_gdkx(
            "xcrdapi.dll",
            "DStorageGetFactory",
            d3d::dstorage_get_factory as *const () as usize,
        );
        self.register_gdkx(
            "gameinput.dll",
            "#1",
            d3d::game_input_create as *const () as usize,
        );
        self.register_gdkx(
            "gameinput.dll",
            "GameInputCreate",
            d3d::game_input_create as *const () as usize,
        );

        // 6b) Dynamic module/import hooks (redirect GetModuleHandle(NULL) to guest PE base,
        //     virtualize LoadLibrary/GetProcAddress for console DLLs, sanitize Xbox VirtualAlloc flags)
        for dll in [
            "api-ms-win-core-libraryloader-l1-2-0.dll",
            "api-ms-win-core-libraryloader-l1-2-1.dll",
            "kernelbase.dll",
            "kernel32.dll",
        ] {
            self.register_gdkx(dll, "GetModuleFileNameA", dynload::hook_get_module_file_name_a as *const () as usize);
            self.register_gdkx(dll, "GetModuleFileNameW", dynload::hook_get_module_file_name_w as *const () as usize);
            self.register_gdkx(dll, "GetModuleHandleA", dynload::hook_get_module_handle_a as *const () as usize);
            self.register_gdkx(dll, "GetModuleHandleW", dynload::hook_get_module_handle_w as *const () as usize);
            self.register_gdkx(dll, "LoadLibraryA", dynload::hook_load_library_a as *const () as usize);
            self.register_gdkx(dll, "LoadLibraryW", dynload::hook_load_library_w as *const () as usize);
            self.register_gdkx(dll, "LoadLibraryExA", dynload::hook_load_library_ex_a as *const () as usize);
            self.register_gdkx(dll, "LoadLibraryExW", dynload::hook_load_library_ex_w as *const () as usize);
            self.register_gdkx(dll, "GetProcAddress", dynload::hook_get_proc_address as *const () as usize);
        }
        for dll in [
            "api-ms-win-core-processenvironment-l1-1-0.dll",
            "kernelbase.dll",
            "kernel32.dll",
        ] {
            self.register_gdkx(dll, "GetCommandLineA", dynload::hook_get_command_line_a as *const () as usize);
        }
        for dll in [
            "ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll",
            "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll",
            "user32.dll",
        ] {
            self.register_gdkx(dll, "RegisterClassExA", dynload::hook_register_class_ex_a as *const () as usize);
            self.register_gdkx(dll, "CreateWindowExA", dynload::hook_create_window_ex_a as *const () as usize);
            self.register_gdkx(dll, "ShowWindow", dynload::hook_show_window as *const () as usize);
        }
        for dll in [
            "api-ms-win-core-memory-l1-1-0.dll",
            "api-ms-win-core-memory-l1-1-1.dll",
            "kernelbase.dll",
            "kernel32.dll",
        ] {
            self.register_gdkx(dll, "VirtualAlloc", xmem::win32_virtual_alloc as *const () as usize);
            if std::env::var("HAMLET_NO_VFREE_HOOK").map_or(true, |v| v != "1") {
                self.register_gdkx(dll, "VirtualFree", xmem::win32_virtual_free as *const () as usize);
            }
        }

        // 6c) Virtual console drive hooks (G:\ -> title package root, T:\ -> isolated scratch)
        for dll in [
            "api-ms-win-core-file-l1-1-0.dll",
            "api-ms-win-core-file-l1-2-0.dll",
            "api-ms-win-core-file-l1-2-1.dll",
            "api-ms-win-core-file-l1-2-2.dll",
            "api-ms-win-core-file-l2-1-0.dll",
            "api-ms-win-core-file-l2-1-1.dll",
            "api-ms-win-core-file-l2-1-2.dll",
            "kernelbase.dll",
            "kernel32.dll",
        ] {
            self.register_gdkx(dll, "CreateFileW", vfs::hook_create_file_w as *const () as usize);
            self.register_gdkx(dll, "CreateDirectoryW", vfs::hook_create_directory_w as *const () as usize);
            self.register_gdkx(dll, "DeleteFileW", vfs::hook_delete_file_w as *const () as usize);
            self.register_gdkx(dll, "RemoveDirectoryW", vfs::hook_remove_directory_w as *const () as usize);
            self.register_gdkx(dll, "FindFirstFileW", vfs::hook_find_first_file_w as *const () as usize);
            self.register_gdkx(dll, "GetFileAttributesW", vfs::hook_get_file_attributes_w as *const () as usize);
            self.register_gdkx(dll, "GetFileAttributesA", vfs::hook_get_file_attributes_a as *const () as usize);
            self.register_gdkx(dll, "GetFileAttributesExW", vfs::hook_get_file_attributes_ex_w as *const () as usize);
            self.register_gdkx(dll, "SetFileAttributesW", vfs::hook_set_file_attributes_w as *const () as usize);
            self.register_gdkx(dll, "GetDiskFreeSpaceExW", vfs::hook_get_disk_free_space_ex_w as *const () as usize);
            self.register_gdkx(dll, "MoveFileExW", vfs::hook_move_file_ex_w as *const () as usize);
            self.register_gdkx(dll, "ReadFile", xmem::hook_read_file as *const () as usize);
            self.register_gdkx(dll, "ReadFileEx", xmem::hook_read_file_ex as *const () as usize);
            self.register_gdkx(dll, "ReadFileScatter", xmem::hook_read_file_scatter as *const () as usize);
        }
        for dll in [
            "api-ms-win-core-io-l1-1-0.dll",
            "api-ms-win-core-io-l1-1-1.dll",
            "kernelbase.dll",
            "kernel32.dll",
        ] {
            self.register_gdkx(dll, "DeviceIoControl", xmem::hook_device_io_control as *const () as usize);
            self.register_gdkx(dll, "GetOverlappedResult", xmem::hook_get_overlapped_result as *const () as usize);
            self.register_gdkx(
                dll,
                "GetOverlappedResultEx",
                xmem::hook_get_overlapped_result_ex as *const () as usize,
            );
            self.register_gdkx(
                dll,
                "GetQueuedCompletionStatus",
                xmem::hook_get_queued_completion_status as *const () as usize,
            );
            self.register_gdkx(
                dll,
                "GetQueuedCompletionStatusEx",
                xmem::hook_get_queued_completion_status_ex as *const () as usize,
            );
        }

        // 7) Audio/DSP (acphal.dll, chad.dll, xapu.dll) — clean-room null ACP + APU heap
        self.register_gdkx("acphal.dll", "AcpHalAllocateShapeContexts", crate::acphal::acphal_allocate_shape_contexts as *const () as usize);
        self.register_gdkx("acphal.dll", "AcpHalCreate", crate::acphal::acphal_create as *const () as usize);
        self.register_gdkx("acphal.dll", "AcpHalReleaseShapeContexts", crate::acphal::acphal_release_shape_contexts as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuAlloc", crate::acphal::apu_alloc as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuCreateHeap", crate::acphal::apu_create_heap as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuFree", crate::acphal::apu_free as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuIsVirtualAddressValid", crate::acphal::apu_is_virtual_address_valid as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuMapApuAddress", crate::acphal::apu_map_apu_address as *const () as usize);
        self.register_gdkx("acphal.dll", "ApuMapVirtualAddress", crate::acphal::apu_map_virtual_address as *const () as usize);
        self.register_gdkx("chad.dll", "XDspActivate", crate::acphal::xdsp_activate as *const () as usize);
        self.register_gdkx(
            "chad.dll",
            "XDspConnectWithMaximumStreamLimit",
            crate::acphal::xdsp_connect_with_maximum_stream_limit as *const () as usize,
        );
        self.register_gdkx("chad.dll", "XDspDeactivate", crate::acphal::xdsp_deactivate as *const () as usize);
        self.register_gdkx("chad.dll", "XDspDisconnect", crate::acphal::xdsp_disconnect as *const () as usize);
        self.register_gdkx("chad.dll", "XDspSubmitCommand", crate::acphal::xdsp_submit_command as *const () as usize);
        self.register_gdkx("xapu.dll", "XApuConnect", crate::acphal::xapu_connect as *const () as usize);
        self.register_gdkx("xapu.dll", "XApuDequeueResult", crate::acphal::xapu_dequeue_result as *const () as usize);
        self.register_gdkx("xapu.dll", "XApuDisconnect", crate::acphal::xapu_disconnect as *const () as usize);
        self.register_gdkx("xapu.dll", "XApuEnqueueCommand", crate::acphal::xapu_enqueue_command as *const () as usize);
        self.register_gdkx("xapu.dll", "XApuGetResultCount", crate::acphal::xapu_get_result_count as *const () as usize);

        // 8) Bink2Scarlett video player (bink.rs)
        for (sym, addr) in crate::bink::exports() {
            self.register_gdkx("bink2scarlett.dll", sym, addr);
        }

        // 9) libHttpClient.GDK.dll (offline stubbed for clean boot)
        for sym in [
            "HCCleanupAsync",
            "HCHttpCallCloseHandle",
            "HCHttpCallCreate",
            "HCHttpCallDuplicateHandle",
            "HCHttpCallGetRequestUrl",
            "HCHttpCallPerformAsync",
            "HCHttpCallRequestGetHeaderAtIndex",
            "HCHttpCallRequestGetNumHeaders",
            "HCHttpCallRequestGetRequestBodyBytes",
            "HCHttpCallRequestGetRetryAllowed",
            "HCHttpCallRequestGetRetryCacheId",
            "HCHttpCallRequestGetRetryDelay",
            "HCHttpCallRequestGetTimeout",
            "HCHttpCallRequestGetTimeoutWindow",
            "HCHttpCallRequestGetUrl",
            "HCHttpCallRequestSetHeader",
            "HCHttpCallRequestSetRequestBodyBytes",
            "HCHttpCallRequestSetRequestBodyString",
            "HCHttpCallRequestSetRetryAllowed",
            "HCHttpCallRequestSetRetryCacheId",
            "HCHttpCallRequestSetRetryDelay",
            "HCHttpCallRequestSetTimeout",
            "HCHttpCallRequestSetTimeoutWindow",
            "HCHttpCallRequestSetUrl",
            "HCHttpCallResponseGetHeader",
            "HCHttpCallResponseGetHeaderAtIndex",
            "HCHttpCallResponseGetNetworkErrorCode",
            "HCHttpCallResponseGetNumHeaders",
            "HCHttpCallResponseGetPlatformNetworkErrorMessage",
            "HCHttpCallResponseGetResponseBodyBytes",
            "HCHttpCallResponseGetResponseBodyBytesSize",
            "HCHttpCallResponseGetResponseString",
            "HCHttpCallResponseGetStatusCode",
            "HCHttpCallSetTracing",
            "HCInitialize",
            "HCSettingsGetTraceLevel",
            "HCTraceImplMessage",
            "HCTraceSetEtwEnabled",
        ] {
            self.register_stub(false, "libhttpclient.gdk.dll", sym, stub_return_ok as *const () as usize);
        }

        // 10) Core GDKX / XGameRuntime / PIX shims
        for dll in ["xgameruntime.dll", "xgameplatform.dll"] {
            self.register_stub(false, dll, "XGameRuntimeInitialize", stub_return_ok as *const () as usize);
            self.register_stub(false, dll, "XGameRuntimeUninitialize", stub_return_void as *const () as usize);
            self.register_stub(false, dll, "InitializeApiImpl", stub_return_ok as *const () as usize);
            self.register_stub(false, dll, "InitializeApiImplEx", stub_return_ok as *const () as usize);
            self.register_stub(false, dll, "InitializeApiImplEx2", stub_return_ok as *const () as usize);
            self.register_stub(false, dll, "UninitializeApiImpl", stub_return_void as *const () as usize);
            self.register_stub(false, dll, "XErrorReport", stub_return_void as *const () as usize);
            self.register_gdkx(
                dll,
                "QueryApiImpl",
                xgrt::query_api_impl as *const () as usize,
            );
            self.register_gdkx(
                dll,
                "XSystemGetDeviceType",
                stub_device_type_series_x as *const () as usize,
            );
            self.register_gdkx(
                dll,
                "XTaskQueueCreate",
                xgrt::xtask_queue_create_export as *const () as usize,
            );
        }
        for dll in ["pixevt.dll", "etwplus.dll"] {
            self.register_stub(false, dll, "PIXBeginEvent", stub_return_void as *const () as usize);
            self.register_stub(false, dll, "PIXEndEvent", stub_return_void as *const () as usize);
            self.register_stub(false, dll, "PIXSetMarker", stub_return_void as *const () as usize);
        }

        // 11) 100% offline air-gap shims (WinHTTP, Winsock2, WinInet, DnsApi, WER)
        net_offline::register_offline_thunks(self);
    }

    /// Resolve a single `(dll, symbol)` pair against Hamlet thunks first, then host Windows DLLs.
    pub fn resolve(&self, dll_name: &str, sym: &ImportSymbol) -> (ResolutionKind, Option<usize>) {
        let dll_lower = dll_name.to_ascii_lowercase();
        let sym_key = match sym {
            ImportSymbol::Name { name, .. } => name.clone(),
            ImportSymbol::Ordinal(ord) => format!("#{ord}"),
        };
        let full_key = format!("{dll_lower}!{sym_key}");

        if let Some(&addr) = self.d3d12x_thunks.get(&full_key) {
            return (ResolutionKind::HamletD3D12X, Some(addr));
        }
        if let Some(&addr) = self.gdkx_thunks.get(&full_key) {
            return (ResolutionKind::HamletGdkx, Some(addr));
        }

        // Never forward console-only or offline-blocked network/WER DLLs to the host OS loader
        if is_console_only_dll(&dll_lower) || net_offline::is_offline_blocked_dll(&dll_lower) {
            return (ResolutionKind::Unresolved, None);
        }

        // Try host Windows 11 DLL pass-through (map Xbox kernelx/api-ms-win names cleanly)
        let host_dll = map_host_dll_name(&dll_lower);
        if let Ok(c_dll) = CString::new(host_dll) {
            let hmod = unsafe { LoadLibraryA(c_dll.as_ptr() as *const u8) };
            if !hmod.is_null() {
                let proc = match sym {
                    ImportSymbol::Name { name, .. } => CString::new(name.as_str())
                        .ok()
                        .and_then(|c_sym| unsafe { GetProcAddress(hmod, c_sym.as_ptr() as *const u8) }),
                    ImportSymbol::Ordinal(ord) => {
                        unsafe { GetProcAddress(hmod, (*ord as usize) as *const u8) }
                    }
                };
                if let Some(func) = proc {
                    return (ResolutionKind::HostPassThrough, Some(func as usize));
                }
            }
        }

        (ResolutionKind::Unresolved, None)
    }

    /// Audit every import in a parsed `PeImage` without executing any guest code.
    pub fn audit_pe(&self, pe: &PeImage) -> ImportAuditReport {
        let mut report = ImportAuditReport {
            total_dlls: pe.imports.len(),
            total_symbols: 0,
            host_passthrough: 0,
            hamlet_d3d12x: 0,
            hamlet_gdkx: 0,
            unresolved: 0,
            per_dll: BTreeMap::new(),
            unresolved_symbols: Vec::new(),
        };

        for dll in &pe.imports {
            self.audit_dll(dll, &mut report);
        }
        report
    }

    fn audit_dll(&self, dll: &DllImports, report: &mut ImportAuditReport) {
        let entry = report
            .per_dll
            .entry(dll.dll_name.to_ascii_lowercase())
            .or_default();
        for imp in &dll.entries {
            report.total_symbols += 1;
            entry.total += 1;
            let (kind, _) = self.resolve(&dll.dll_name, &imp.symbol);
            match kind {
                ResolutionKind::HostPassThrough => {
                    report.host_passthrough += 1;
                    entry.host_passthrough += 1;
                }
                ResolutionKind::HamletD3D12X => {
                    report.hamlet_d3d12x += 1;
                    entry.hamlet_d3d12x += 1;
                }
                ResolutionKind::HamletGdkx => {
                    report.hamlet_gdkx += 1;
                    entry.hamlet_gdkx += 1;
                }
                ResolutionKind::Unresolved => {
                    report.unresolved += 1;
                    entry.unresolved += 1;
                    let sym_name = match &imp.symbol {
                        ImportSymbol::Name { name, .. } => name.clone(),
                        ImportSymbol::Ordinal(o) => format!("#{o}"),
                    };
                    report
                        .unresolved_symbols
                        .push(format!("{}!{sym_name}", dll.dll_name));
                }
            }
        }
    }
}

fn is_console_only_dll(dll_lower: &str) -> bool {
    matches!(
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
            | "xaudio2_9redist.dll"
            | "gameinput.dll"
    )
}

fn map_host_dll_name(dll_lower: &str) -> &str {
    match dll_lower {
        "kernelx.dll" => "kernelbase.dll",
        other => other,
    }
}

unsafe extern "system" fn stub_return_ok() -> i32 {
    0 // S_OK
}

unsafe extern "system" fn stub_return_void() {}

unsafe extern "system" fn stub_device_type_series_x() -> u32 {
    xgrt::DEVICE_TYPE_SERIES_X
}

/// Diagnostic trap called if a guest binary invokes an unresolved import slot.
pub unsafe extern "system" fn unresolved_import_trap() -> *mut c_void {
    crate::boot::record_trap_hit("unresolved_import");
    std::ptr::null_mut()
}
