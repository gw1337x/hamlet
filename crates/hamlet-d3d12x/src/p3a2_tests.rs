//! Milestone 6 phase 3A-2: `ExecuteIndirect` lowering and sampled-texture dirty tracking.

use super::*;
use crate::cmd::{IndirectLowering, indirect_lowering, indirect_lowering_with_offset};
use crate::com::*;
use crate::present_tests::intro::{buffer, committed, deserialize, root_signature, shader};
use crate::present_tests::{Objects, release, vfn};
use hamlet_vk::RecordedCmd;
use std::ffi::c_void;
use std::ptr::null_mut;

/// `D3D12_COMMAND_SIGNATURE_DESC` with one argument of type `ty`.
#[repr(C)]
struct SignatureDesc {
    stride: u32,
    count: u32,
    args: *const u32,
    node_mask: u32,
}

/// `CreateCommandSignature` (device slot 41) with a single argument of type `ty`.
pub(crate) unsafe fn command_signature(dev: *mut c_void, stride: u32, ty: u32) -> *mut c_void {
    let arg = [ty, 0, 0, 0u32];
    let d = SignatureDesc { stride, count: 1, args: arg.as_ptr(), node_mask: 0 };
    let mut s = null_mut();
    type F = unsafe extern "system" fn(*mut c_void, *const c_void, *mut c_void, *const Guid, *mut *mut c_void) -> HResult;
    unsafe { assert_eq!(vfn::<F>(dev, 41)(dev, &d as *const _ as _, null_mut(), &Guid::default(), &mut s), S_OK) };
    s
}

pub(crate) type FnExecuteIndirect = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64);

/// The five signatures the title creates at boot (m6 p3a1 `a7` log) and padding / mixed cases.
#[test]
fn indirect_lowering_matches_the_measured_signatures() {
    assert_eq!(indirect_lowering(&[0]), IndirectLowering::Draw { indexed: false });
    assert_eq!(indirect_lowering(&[1]), IndirectLowering::Draw { indexed: true });
    assert_eq!(indirect_lowering(&[2]), IndirectLowering::Dispatch);
    assert_eq!(indirect_lowering(&[105]), IndirectLowering::Dispatch);
    assert_eq!(indirect_lowering(&[10]), IndirectLowering::Mesh);
    assert_eq!(indirect_lowering(&[100, 0, 100]), IndirectLowering::Draw { indexed: false }, "padding is ignored");
    assert_eq!(indirect_lowering(&[5, 0]), IndirectLowering::Unsupported, "root constants per command");
    assert_eq!(indirect_lowering(&[]), IndirectLowering::Unsupported);
    assert_eq!(
        indirect_lowering_with_offset(&[(100, 8), (0, 0), (100, 4)]),
        (IndirectLowering::Draw { indexed: false }, 8),
        "leading X_PADDING shifts arg offset while trailing padding does not"
    );
    assert_eq!(
        indirect_lowering_with_offset(&[(100, 3), (0, 0)]),
        (IndirectLowering::Unsupported, 0),
        "unaligned leading X_PADDING is rejected"
    );
}

fn recorded(l: *mut c_void) -> Vec<RecordedCmd> {
    match unsafe { &proxy::obj(l).state } {
        proxy::ProxyState::CommandList(c) => c.recorded(),
        _ => unreachable!(),
    }
}

/// `ExecuteIndirect(DRAW / DRAW_INDEXED)` with a native PSO bound records a GPU-sourced draw at
/// the argument buffer's host address, after user SGPRs with base vertex 0; `DISPATCH_MESH`
/// and a draw without a native PSO record nothing.
#[test]
fn execute_indirect_draw_records_a_gpu_sourced_draw() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    unsafe {
        let o = Objects::new(&rt);
        let (dev, l) = (o.dev, o.list);
        let rs = root_signature(dev, &[], 0);
        let pso = deserialize(dev, rs, &[0u8; 388], &shader("Vertex_d1_VS_Clear.bin"), &shader("Pixel_d1_PS_Clear.bin"));
        let args = committed(dev, &buffer(4096));
        let host = rt.resource_state(args).unwrap().backing.cpu().unwrap().0 as u64;
        let draw = command_signature(dev, 16, 0);
        let indexed = command_signature(dev, 20, 1);
        let mesh = command_signature(dev, 12, 10);
        type FPtr = unsafe extern "system" fn(*mut c_void, *mut c_void);
        let ei = vfn::<FnExecuteIndirect>(l, 61);

        // No PSO bound: skipped.
        ei(l, draw, 1, args, 0, null_mut(), 0);
        assert!(!recorded(l).iter().any(|c| matches!(c, RecordedCmd::DrawIndirect { .. })));

        vfn::<FPtr>(l, 25)(l, pso);
        vfn::<FPtr>(l, 34)(l, rs);
        ei(l, draw, 1, args, 256, null_mut(), 0);
        ei(l, indexed, 2, args, 512, null_mut(), 0);
        ei(l, mesh, 1, args, 1024, null_mut(), 0);
        // An argument range past the buffer is rejected.
        ei(l, draw, 1, args, 4090, null_mut(), 0);
        let rec = recorded(l);
        let draws: Vec<&RecordedCmd> = rec.iter().filter(|c| matches!(c, RecordedCmd::DrawIndirect { .. })).collect();
        assert_eq!(
            draws,
            vec![
                &RecordedCmd::DrawIndirect { args: host + 256, max_count: 1, stride: 16, indexed: false, count_args: 0 },
                &RecordedCmd::DrawIndirect { args: host + 512, max_count: 2, stride: 20, indexed: true, count_args: 0 },
            ]
        );
        // Each indirect draw follows its user SGPRs, with s2 (base vertex) = 0.
        let at = rec.iter().position(|c| matches!(c, RecordedCmd::DrawIndirect { .. })).unwrap();
        match &rec[at - 1] {
            RecordedCmd::SetGraphicsUserSgprs { sgprs, .. } => assert_eq!(sgprs[2], 0),
            other => panic!("expected user SGPRs before the indirect draw, got {other:?}"),
        }
        let calls = rt.telemetry.snapshot();
        let n = |k: &str| calls.call_counts.get(k).copied().unwrap_or(0);
        assert_eq!(n("ID3D12GraphicsCommandList::ExecuteIndirect(DRAW)"), 1, "{:?}", calls.call_counts);
        assert_eq!(n("ID3D12GraphicsCommandList::ExecuteIndirect(DRAW_INDEXED)"), 1);
        // Phase 3A-3: DISPATCH_MESH with a VS/PS PSO bound (or without the mesh stage) is skipped
        // with its reason.
        let mesh_skips: u64 = calls.call_counts.iter().filter(|(k, _)| k.starts_with("ID3D12GraphicsCommandList::ExecuteIndirect(skipped:DISPATCH_MESH")).map(|(_, v)| *v).sum();
        assert_eq!(mesh_skips, 1, "{:?}", calls.call_counts);
        assert_eq!(n("ID3D12GraphicsCommandList::ExecuteIndirect(skipped:no-native-pso)"), 1);
        assert_eq!(n("ID3D12GraphicsCommandList::ExecuteIndirect(skipped:args-not-cpu-visible)"), 1);
        for p in [draw, indexed, mesh, args, pso, rs] {
            release(p);
        }
        o.release_all();
    }
}

/// A write seen through an API marks exactly the sampled textures it overlaps; marked ones are
/// queued once until checked.
#[test]
fn dirty_marks_hit_only_overlapping_textures() {
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 65, // A8_UNORM, like the glyph atlas
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    };
    let a = crate::device::sampled_texture(1, None, &desc, None, 0x10_0000, 1 << 20).unwrap();
    let b = crate::device::sampled_texture(2, None, &desc, None, 0x20_0000, 1 << 20).unwrap();
    let mem = crate::gpu::GpuMemory::default();
    mem.track_sampled(a.clone());
    mem.track_sampled(b);
    mem.with_sampled(|s| {
        for t in s.by_key.values_mut() {
            t.skip = 60;
        }
    });
    assert_eq!(mem.mark_sampled_dirty(0x10_0000 + a.bytes - 1, 16, "Unmap"), 1, "last byte of a");
    assert_eq!(mem.mark_sampled_dirty(0x10_0000 + a.bytes, 0x1000, "Unmap"), 0, "gap between a and b");
    assert_eq!(mem.mark_sampled_dirty(0x10_0000, 0x20_0000, "CopyBufferRegion"), 1, "b again; a already queued");
    assert_eq!(mem.mark_sampled_dirty(0, 0x1000, "Unmap"), 0);
    mem.with_sampled(|s| {
        assert_eq!(s.dirty, vec![1, 2]);
        assert!(s.by_key[&1].dirty && s.by_key[&2].dirty);
        assert_eq!((s.by_key[&1].skip, s.by_key[&2].skip), (0, 0), "back-off cleared");
        assert_eq!(s.dirty_by_via.get("Unmap"), Some(&1));
        assert_eq!(s.dirty_by_via.get("CopyBufferRegion"), Some(&1));
    });
}

/// The glyph atlas is 2048 x 2048 A8 (4 MiB): it fits the dynamic-texture limit.
#[test]
fn glyph_atlas_size_is_dynamic() {
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        width: 2048,
        height: 2048,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 65,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..Default::default()
    };
    let t = crate::device::sampled_texture(3, None, &desc, None, 0x10_0000, 8 << 20).unwrap();
    assert_eq!(t.bytes, 4 << 20);
    assert!(t.bytes <= crate::vk_bridge::DYNAMIC_TEXTURE_MAX_BYTES);
}
