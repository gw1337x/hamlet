//! Milestone 6 phase 3G unit tests: frontend texture index recycling and the shared-module
//! registration path.

use super::*;
use hamlet_vk::textures::MAX_SAMPLED_IMAGES;

/// A destroyed texture's index is handed out again; before, every key ever seen kept its
/// index and the range ran out (`exhausted` fallbacks: 406 to 1,106 views per run).
#[test]
fn frontend_texture_indices_are_recycled() {
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let g = &rt.gpu;
    let total = (MAX_SAMPLED_IMAGES - crate::gpu::UAV_INDEX_END) as u64;
    // Fill the whole range: every key gets its own index, and asking again returns the same.
    for k in 0..total {
        assert_eq!(g.texture_index(0x1000 + k), crate::gpu::UAV_INDEX_END + k as u32);
    }
    assert_eq!(g.texture_index(0x1000 + 7), crate::gpu::UAV_INDEX_END + 7);
    assert_eq!(g.texture_index(0xdead_0000), 0, "range exhausted");
    assert_eq!(g.texture_index_stats(), (total as usize, 0));
    // Releasing with the wrong index (a stale report) changes nothing.
    g.release_texture_index(0x1000 + 5, crate::gpu::UAV_INDEX_END + 6);
    assert_eq!(g.texture_index(0xdead_0000), 0);
    // A released index serves the next new key; the released key is new again afterwards.
    g.release_texture_index(0x1000 + 5, crate::gpu::UAV_INDEX_END + 5);
    assert_eq!(g.texture_index(0xdead_0000), crate::gpu::UAV_INDEX_END + 5);
    assert_eq!(g.texture_index(0x1000 + 5), 0, "its index went to another texture");
    assert_eq!(g.texture_index_stats(), (total as usize, 1));
    // Releasing twice does not free the index twice.
    g.release_texture_index(0xdead_0000, crate::gpu::UAV_INDEX_END + 5);
    g.release_texture_index(0xdead_0000, crate::gpu::UAV_INDEX_END + 5);
    assert_eq!(g.texture_index(0xdead_aaaa), crate::gpu::UAV_INDEX_END + 5);
    assert_eq!(g.texture_index(0xdead_bbbb), 0);
}

/// The compile entry points live in `native_compile.rs` (the file the compiler id hashes) and
/// are still reachable through `gpu`.
#[test]
fn compile_options_are_reexported_from_gpu() {
    assert_eq!(crate::gpu::USER_SGPRS, crate::native_compile::USER_SGPRS);
    assert_eq!(crate::gpu::NGG_DEFAULT_RSRC, (0x022c_0343, 0x0009_0022));
    let regs = crate::gpu::ComputeRegs { rsrc1: 0, rsrc2: 0x8c, threads: [64, 1, 1], wave32: false };
    assert_eq!((regs.wave_size(), regs.user_sgpr_count()), (64, 6));
    // The build script names that file.
    let build = include_str!("../build.rs");
    assert!(build.contains("native_compile.rs") && !build.contains("join(\"gpu.rs\")"));
}

/// Registrations share their modules with the compile cache (no copy per PSO), and a recorded
/// pass turns into a pipeline variant for the PSO it is replayed on.
#[test]
fn recorded_variants_replay_on_another_pso_pointer() {
    use hamlet_vk::ash::vk;
    let v = crate::recipes::Variant { topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(), rect_list: false, depth: vk::Format::D32_SFLOAT_S8_UINT.as_raw(), colors: vec![vk::Format::R16G16B16A16_SFLOAT.as_raw()] };
    let a = v.for_pso(0x1000);
    let b = v.for_pso(0x2000);
    assert_eq!((a.pso, b.pso), (0x1000, 0x2000));
    assert_eq!(a.pass, b.pass);
    assert_eq!(a.pass.colors, vec![vk::Format::R16G16B16A16_SFLOAT]);
    assert_eq!(a.pass.depth, vk::Format::D32_SFLOAT_S8_UINT);
    assert_eq!(crate::recipes::Variant::of(&b), v);
    // The shared registration keeps the caller's allocation.
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let spirv = std::sync::Arc::new(vec![0x0723_0203u32; 16]);
    rt.register_compiled_compute_shared(0x3000, std::sync::Arc::clone(&spirv), 64, 64);
    assert_eq!(std::sync::Arc::strong_count(&spirv), 2);
}

/// m6 p3h: under index pressure, placed raw views (no resource) not created again for
/// `EVICT_IDLE_PRESENTS` are released oldest first, at most one batch until the presenter has
/// reset their slots; views of resources are never chosen.
#[test]
fn stale_placed_views_are_released_under_pressure() {
    use crate::gpu::{EVICT_BATCH, EVICT_IDLE_PRESENTS};
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let g = &rt.gpu;
    let d = crate::com::ResourceDesc {
        dimension: crate::com::RESOURCE_DIMENSION_TEXTURE2D,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: crate::com::SampleDesc { count: 1, quality: 0 },
        layout: 0x100,
        ..Default::default()
    };
    let make = |key: u64, resource: Option<u64>| crate::device::sampled_texture(key, resource, &d, None, 0x1000_0000 + key * 0x1000, 0x1000).unwrap();
    for k in 0..3000u64 {
        assert_ne!(g.track_sampled(make(0x10_0000 + k, None)), 0);
    }
    assert_ne!(g.track_sampled(make(0x90_0000, Some(1))), 0);
    // Views were touched at the present count of their creation (other tests advance it
    // concurrently): measure idleness from well after that.
    let later = crate::vk_bridge::present_count() + 1_000_000;
    // Nothing is idle long enough yet.
    g.evict_stale_placed(0);
    assert!(g.take_evicted().is_empty());
    g.evict_stale_placed(later + EVICT_IDLE_PRESENTS);
    let a = g.take_evicted();
    assert_eq!(a.len(), EVICT_BATCH);
    assert!(a.iter().all(|(k, _)| *k != 0x90_0000));
    for (k, i) in &a {
        g.release_texture_index(*k, *i);
    }
    assert_eq!(g.texture_index_stats().1, EVICT_BATCH as u64);
    // The next batch takes the rest of the placed views, never the resource's.
    g.evict_stale_placed(later + EVICT_IDLE_PRESENTS);
    let b = g.take_evicted();
    assert_eq!(b.len(), 3000 - EVICT_BATCH);
    assert!(b.iter().all(|(k, _)| *k != 0x90_0000));
}
