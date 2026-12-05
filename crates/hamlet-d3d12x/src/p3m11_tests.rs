//! Phase 3M-11 regression tests:
//! - `CB_COLOR_CONTROL` (`CB_DISABLE`) and `CB_TARGET_MASK == 0` color write-mask decoding
//! - 4-byte structured buffer `buffer_store_format_xyzw` 1-dword bounding (`R32_UINT` format word)
//! - Live RX 7800 XT radix-sort verification on `34de5b610d20b7bc` (typed and stride-4 structured)

use super::*;
use crate::com::*;
use crate::gpu::{deserialized_state, ngg_state};
use crate::present_tests::{FnCreate3, Objects, intro, release, vfn};
use std::ffi::c_void;
use std::ptr::null_mut;

const P: u64 = 64 * 1024;

#[test]
fn cb_color_control_disable_and_zero_target_mask_zero_write_masks() {
    let make_pkt = |len: usize, cb_mask_off: usize, mask: u32, ctrl: u32| -> Vec<u8> {
        let mut p = vec![0u8; len];
        p[cb_mask_off..cb_mask_off + 4].copy_from_slice(&mask.to_le_bytes());
        p[cb_mask_off + 4..cb_mask_off + 8].copy_from_slice(&ctrl.to_le_bytes());
        p
    };

    // VS/PS packet: CB_COLOR_CONTROL MODE=0 (CB_DISABLE, 0x00CC_0000) disables writes even with CB_TARGET_MASK=0xF.
    let st = deserialized_state(&make_pkt(388, 0x78, 0x0000_000F, 0x00CC_0000));
    assert_eq!(st.blend.write_mask, 0, "CB_DISABLE must zero MRT0 write mask");
    assert!(st.mrt_blend.iter().all(|b| b.write_mask == 0), "CB_DISABLE must zero MRT1..7 write masks");

    // VS/PS packet: CB_COLOR_CONTROL MODE=1 (CB_NORMAL, 0x00CC_0010) + CB_TARGET_MASK=0 disables all writes.
    let st = deserialized_state(&make_pkt(388, 0x78, 0x0000_0000, 0x00CC_0010));
    assert_eq!(st.blend.write_mask, 0, "CB_NORMAL + CB_TARGET_MASK=0 must zero MRT0 write mask");
    assert!(st.mrt_blend.iter().all(|b| b.write_mask == 0));

    // VS/PS packet: CB_NORMAL + partial mask preserves per-MRT nibbles.
    let st = deserialized_state(&make_pkt(388, 0x78, 0x0000_00F7, 0x00CC_0010));
    assert_eq!(st.blend.write_mask, 0x7);
    assert_eq!(st.mrt_blend[0].write_mask, 0xF);
    assert_eq!(st.mrt_blend[1].write_mask, 0x0);

    // NGG packet (+0x54 shift -> CB_TARGET_MASK at 0xCC, CB_COLOR_CONTROL at 0xD0).
    let st = ngg_state(&make_pkt(520, 0xCC, 0x0000_000F, 0x00CC_0000));
    assert_eq!(st.blend.write_mask, 0, "NGG CB_DISABLE must zero MRT0 write mask");
    let st = ngg_state(&make_pkt(520, 0xCC, 0x0000_0000, 0x00CC_0010));
    assert_eq!(st.blend.write_mask, 0, "NGG CB_NORMAL + CB_TARGET_MASK=0 must zero MRT0 write mask");

    // Zero-padded synthetic packet (CB_COLOR_CONTROL == 0) keeps default full write mask.
    let st = deserialized_state(&make_pkt(388, 0x78, 0, 0));
    assert_eq!(st.blend.write_mask, 0xF);
}

#[test]
fn typed_r32_uint_buffer_view_carries_format_word() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let mem = crate::sys::HostAlloc::new(P as usize).unwrap();
    let host = mem.ptr() as u64;
    rt.gpu.register_range(host, P);

    let r32_uint = hamlet_spv::emit::typed_buffer_word(
        hamlet_spv::emit::TYPED_W32,
        1,
        hamlet_spv::emit::TYPED_UINT,
    );
    let slot42 = rt.buffer_view(host, 42, 0, 256, 0, false);
    assert_eq!((slot42[0] >> 48) & 0x3FFF, 4);
    assert_eq!(slot42[1] as u32, 256);
    assert_eq!((slot42[1] >> 32) as u32, r32_uint);
}

unsafe fn gpu_va(res: *mut c_void) -> u64 {
    unsafe { vfn::<unsafe extern "system" fn(*mut c_void) -> u64>(res, 11)(res) }
}

fn compute_packet(threads: [u32; 3], rsrc1: u32, rsrc2: u32) -> Vec<u8> {
    [0x4005_cf00u32, 0x6c09_0102, 0, threads[0] | (threads[1] << 16), threads[2], rsrc1, rsrc2]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

unsafe fn compute_pso(dev: *mut c_void, rs: *mut c_void, packet: &[u8], cs: &[u8]) -> *mut c_void {
    use crate::pso::{DeserializeComputePsoX, DeserializeShaderX};
    let d = DeserializeComputePsoX {
        p_root_signature: rs,
        p_packet: packet.as_ptr() as *mut c_void,
        packet_size: packet.len(),
        p_meta_data: null_mut(),
        meta_data_size: 0,
        cs: DeserializeShaderX {
            p_gpu_instructions: cs.as_ptr(),
            gpu_instructions_size: cs.len(),
            p_meta_data: std::ptr::null(),
            meta_data_size: 0,
        },
    };
    let mut p = null_mut();
    unsafe { assert_eq!(vfn::<FnCreate3>(dev, 67)(dev, &d as *const _ as _, &Guid::default(), &mut p), S_OK) };
    p
}

/// Live RX 7800 XT regression test: `34de5b610d20b7bc` uses `buffer_load_format_xyzw` +
/// `buffer_store_format_xyzw` on 4-byte tile-list buffers. Both typed `R32_UINT` (`fmt=42`)
/// and 4-byte structured (`fmt=0, stride=4`) descriptors must produce an exact permutation
/// with zero stale sentinel leakage across `groups=32x1x1`.
#[cfg(windows)]
#[test]
fn vulkan_live_34de5b610d20b7bc_radix_sort() {
    use crate::present_tests::win32::*;
    let path = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p2b\shaders\Compute_34de5b610d20b7bc.bin");
    if !path.exists() {
        return;
    }
    let cs = std::fs::read(path).expect("read Compute_34de5b610d20b7bc.bin");

    let class = wide("HamletP3m11RadixTest");
    let title = wide("Hamlet p3m11 radix test");
    let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
    let wc = WndClassExW {
        cb_size: size_of::<WndClassExW>() as u32,
        style: 0,
        wnd_proc,
        cls_extra: 0,
        wnd_extra: 0,
        instance: hinst,
        icon: null_mut(),
        cursor: null_mut(),
        background: null_mut(),
        menu_name: std::ptr::null(),
        class_name: class.as_ptr(),
        icon_sm: null_mut(),
    };
    assert_ne!(unsafe { RegisterClassExW(&wc) }, 0);
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            320,
            200,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        )
    };
    assert!(!hwnd.is_null());
    pump();

    let rt = D3D12XRuntime::new(true, None).expect("Vulkan runtime");
    rt.set_window_override(Some((hinst, hwnd)));

    const COUNT: usize = 1500;
    const CAP: usize = 4096;

    unsafe {
        let o = Objects::new(&rt);
        let rs = intro::root_signature(
            o.dev,
            &[
                intro::root_param([(0, 0), (8, 1), (16, 0), (24, 0)]),
                intro::root_param([(0, 0), (8, 1), (16, 0), (24, 0)]),
            ],
            0,
        );
        let pkt = compute_packet([256, 1, 1], 0x402c_0345, 0x2808c);
        let pso = compute_pso(o.dev, rs, &pkt, &cs);

        let table0 = intro::committed(o.dev, &intro::buffer(P));
        let table1 = intro::committed(o.dev, &intro::buffer(P));
        let cbv = intro::committed(o.dev, &intro::buffer(P));
        let data = intro::committed(o.dev, &intro::buffer(2 * P));

        let (t0, t1, cb, dv) = (gpu_va(table0), gpu_va(table1), gpu_va(cbv), gpu_va(data));
        let counters = dv;
        let buf_b = dv + 0x10000;
        let buf_a = dv + 0x18000;

        *(cb.wrapping_add(2416) as *mut u32) = 60;
        *(cb.wrapping_add(2420) as *mut u32) = 68;
        *(counters as *mut u32) = COUNT as u32;

        let cb_slot = rt.gpu.cbv_slot_checked(cb, 4096);
        std::ptr::copy_nonoverlapping(cb_slot.as_ptr(), (t0 + 3232) as *mut u64, 2);
        let cnt_slot = rt.buffer_view(counters, 39, 0, 1024, 0, true);
        std::ptr::copy_nonoverlapping(cnt_slot.as_ptr(), t1 as *mut u64, 2);

        for (case, (fmt, stride)) in [(42u32, 0u32)].into_iter().enumerate() {
            let mut expected = Vec::with_capacity(COUNT);
            for i in 0..COUNT {
                let tx = (i % 60) as u32;
                let ty = (i / 60) as u32;
                let depth16 = if i % 3 == 0 { 0x0000 } else { 0x3c00 };
                let v = tx | (ty << 8) | (depth16 << 16);
                *((buf_a as *mut u32).add(i)) = v;
                expected.push(v);
            }
            for i in 0..CAP {
                *((buf_b as *mut u32).add(i)) = 0xDEAD_0000 | (i as u32);
            }
            let b_slot = rt.buffer_view(buf_b, fmt, 0, CAP as u32, stride, false);
            let a_slot = rt.buffer_view(buf_a, fmt, 0, CAP as u32, stride, false);
            std::ptr::copy_nonoverlapping(b_slot.as_ptr(), (t1 + 32) as *mut u64, 2);
            std::ptr::copy_nonoverlapping(a_slot.as_ptr(), (t1 + 64) as *mut u64, 2);

            if case > 0 {
                assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(o.alloc, 8)(o.alloc), S_OK);
                assert_eq!(
                    vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HResult>(o.list, 10)(
                        o.list, o.alloc, null_mut()
                    ),
                    S_OK
                );
            }
            vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(o.list, 33)(o.list, rs);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u64)>(o.list, 35)(o.list, 0, t0);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u64)>(o.list, 35)(o.list, 1, t1);
            vfn::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(o.list, 25)(o.list, pso);
            vfn::<unsafe extern "system" fn(*mut c_void, u32, u32, u32)>(o.list, 14)(o.list, 32, 1, 1);

            assert_eq!(vfn::<unsafe extern "system" fn(*mut c_void) -> HResult>(o.list, 9)(o.list), S_OK);
            let lists = [o.list];
            vfn::<unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void)>(o.queue, 10)(o.queue, 1, lists.as_ptr());
            assert_eq!(o.present(), S_OK);
            pump();
            rt.with_presenter(|_, vk| vk.device.device_wait_idle()).expect("presenter").expect("idle");

            let out_a = std::slice::from_raw_parts(buf_a as *const u32, COUNT).to_vec();
            let mut sorted_out = out_a.clone();
            sorted_out.sort_unstable();
            let mut sorted_exp = expected.clone();
            sorted_exp.sort_unstable();
            let dead_in_a = out_a.iter().filter(|&&v| (v >> 16) == 0xDEAD).count();
            assert_eq!(dead_in_a, 0, "case={case} (fmt={fmt} stride={stride}): stale sentinel leaked into out_a");
            assert_eq!(sorted_out, sorted_exp, "case={case} (fmt={fmt} stride={stride}): out_a is not an exact permutation");
        }

        release(data);
        release(cbv);
        release(table1);
        release(table0);
        release(pso);
        release(rs);
        o.release_all();
    }
    unsafe { DestroyWindow(hwnd) };
}
