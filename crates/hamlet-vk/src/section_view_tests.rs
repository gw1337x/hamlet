//! Can `VK_EXT_external_memory_host` import a host range made of several pagefile-backed
//! section views (one per 64 KiB placeholder slot, as `xmem` maps physical pages)? Measured
//! here so the graphics `MEM_PHYSICAL` reservations can use real shared views.

use crate::host_mem::HostMemoryImporter;
use crate::{VkConfig, VkContext};
use ash::vk;
use std::ffi::c_void;

const PAGE: usize = 64 * 1024;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READWRITE: u32 = 0x04;
const FILE_MAP_ALL_ACCESS: u32 = 0xF001F;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(f: isize, sa: *const c_void, prot: u32, hi: u32, lo: u32, name: *const u16) -> *mut c_void;
    fn MapViewOfFile(h: *mut c_void, access: u32, hi: u32, lo: u32, n: usize) -> *mut c_void;
    fn UnmapViewOfFile(p: *const c_void) -> i32;
    fn CloseHandle(h: *mut c_void) -> i32;
    fn VirtualFree(p: *mut c_void, n: usize, t: u32) -> i32;
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const u8) -> *const c_void;
}

type FnVirtualAlloc2 = unsafe extern "system" fn(*mut c_void, *const c_void, usize, u32, u32, *mut c_void, u32) -> *mut c_void;
type FnMapViewOfFile3 =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u64, usize, u32, u32, *mut c_void, u32) -> *mut c_void;
type FnUnmapViewOfFile2 = unsafe extern "system" fn(*mut c_void, *const c_void, u32) -> i32;

fn proc_addr<F>(name: &[u8]) -> F {
    unsafe {
        let p = GetProcAddress(LoadLibraryA(b"kernelbase.dll\0".as_ptr()), name.as_ptr());
        assert!(!p.is_null());
        std::mem::transmute_copy::<*const c_void, F>(&p)
    }
}

#[test]
fn host_import_of_adjacent_section_views_aliases_the_section() {
    let va2: FnVirtualAlloc2 = proc_addr(b"VirtualAlloc2\0");
    let mv3: FnMapViewOfFile3 = proc_addr(b"MapViewOfFile3\0");
    let uv2: FnUnmapViewOfFile2 = proc_addr(b"UnmapViewOfFile2\0");
    let proc = usize::MAX as *mut c_void;

    let vk = VkContext::new(&VkConfig {
        app_name: "Hamlet-section-view".to_string(),
        enable_validation: true,
        enable_sync_validation: true,
        ..Default::default()
    })
    .expect("Vulkan context with validation");
    assert!(vk.caps.has_external_memory_host);

    // A 4-page section, and 4 placeholder slots holding pages 2, 0, 3, 1 (out of order, so the
    // range is several views and not one).
    let section = unsafe { CreateFileMappingW(-1, std::ptr::null(), PAGE_READWRITE, 0, (4 * PAGE) as u32, std::ptr::null()) };
    assert!(!section.is_null());
    let cpu = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 0) } as *mut u8;
    assert!(!cpu.is_null());
    let base = unsafe { va2(proc, std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) } as usize;
    assert_ne!(base, 0);
    for i in 0..3 {
        assert_ne!(unsafe { VirtualFree((base + i * PAGE) as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) }, 0);
    }
    let order = [2usize, 0, 3, 1];
    for (slot, &page) in order.iter().enumerate() {
        let v = unsafe {
            mv3(section, proc, (base + slot * PAGE) as *mut c_void, (page * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(v as usize, base + slot * PAGE, "slot {slot}");
    }

    let mut importer = HostMemoryImporter::new(&vk);
    let imported = importer.import_region(&vk, base as *const u8, 4 * PAGE);
    eprintln!("import of 4 adjacent section views: {:?}", imported.as_ref().map(|b| format!("{b:#x}")));
    let bda = imported.expect("host import of a range made of section views");
    assert_ne!(bda, 0);
    let (buffer, off) = importer.resolve_buffer(base as u64).unwrap();

    // GPU fill of slot 1 (section page 0) with a pattern; the CPU sees it through its own view.
    unsafe {
        let pool = vk
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk.queue_families.graphics_compute), None)
            .unwrap();
        let cb = vk
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .unwrap()[0];
        vk.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        vk.device.cmd_fill_buffer(cb, buffer, off + PAGE as u64, PAGE as u64, 0xA5A5_5A5A);
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        vk.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        vk.device.end_command_buffer(cb).unwrap();
        let fence = vk.device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let cbs = [cb];
        {
            let q = vk.graphics_queue.lock().unwrap();
            vk.device.queue_submit(*q, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).unwrap();
        }
        vk.device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        vk.device.destroy_fence(fence, None);
        vk.device.destroy_command_pool(pool, None);
    }
    let page0 = unsafe { std::slice::from_raw_parts(cpu as *const u32, PAGE / 4) };
    assert!(page0.iter().all(|&w| w == 0xA5A5_5A5A), "GPU write through the imported views reaches the section");
    // A CPU write through the section shows in the slot view the GPU imported (slot 0 = page 2).
    unsafe { *cpu.add(2 * PAGE + 8) = 0x3C };
    assert_eq!(unsafe { *((base + 8) as *const u8) }, 0x3C);

    drop(importer);
    vk.validation.assert_clean().expect("0 VVL errors / warnings");
    unsafe {
        for slot in 0..4 {
            uv2(proc, (base + slot * PAGE) as *const c_void, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base as *mut c_void, 4 * PAGE, MEM_RELEASE | 0x1);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        UnmapViewOfFile(cpu as *const c_void);
        CloseHandle(section);
    }
}
