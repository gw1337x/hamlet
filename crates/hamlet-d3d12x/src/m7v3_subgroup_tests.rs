//! M7-V3 ticket 02: the subgroup size of a compiled compute / mesh artifact is carried from the
//! compile result through the compile caches and the on-disk SPIR-V record, so a warm-cache
//! load hands pipeline creation the persisted value without recompiling.

use crate::gpu::{CompileCache, ComputeCompileCache, ComputeRegs, NativeCompute, NativeProgram, graphics_disk_key};
use crate::native_compile::{NGG_DEFAULT_RSRC, compile_native_compute_spirv, compile_native_mesh_spirv};
use crate::spirv_disk::{KIND_COMPUTE, Record, TestPackDir, compiler_id_for_variant, store_for_compiler_id};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{NggTriangle, kernel_flat_param_ps, kernel_ngg_triangle};
use hamlet_vk::GraphicsState;
use std::sync::atomic::Ordering;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn endpgm_cs() -> Vec<u8> {
    let mut a = RdnaAssembler::new();
    a.s_endpgm();
    bytes(&a.finish())
}

fn regs(wave32: bool) -> ComputeRegs {
    ComputeRegs { rsrc1: 0xC0 << 12, rsrc2: (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9), threads: [8, 6, 1], wave32 }
}

/// Pins Wave32 Narrowing off on this thread until dropped. Narrowing is on by default
/// (ticket 08), and any earlier runtime test in the process sets the device capability, so an
/// accepted guest Wave64 program could otherwise report 32. These tests carry the guest size.
struct NarrowOff;

impl NarrowOff {
    fn pin() -> Self {
        hamlet_spv::set_narrow_wave32_override(Some(false));
        Self
    }
}

impl Drop for NarrowOff {
    fn drop(&mut self) {
        hamlet_spv::set_narrow_wave32_override(None);
    }
}

fn ngg_program() -> NativeProgram {
    let gs = bytes(&kernel_ngg_triangle(NggTriangle { params: 1, clip: false }));
    let ps = bytes(&kernel_flat_param_ps());
    NativeProgram::new_mesh(gs, ps, GraphicsState::default(), NGG_DEFAULT_RSRC)
}

#[test]
fn compile_caches_report_the_artifact_subgroup_size() {
    let _narrow = NarrowOff::pin();
    let cache = ComputeCompileCache::default();
    let cs = NativeCompute::new(endpgm_cs(), Vec::new(), Vec::new(), Vec::new());
    for (wave32, want) in [(false, 64), (true, 32)] {
        let c = cache.get_or_compile_compute(&cs, &regs(wave32), None, false).expect("compute compiles");
        assert_eq!(c.subgroup_size, want, "compute wave32={wave32}");
        // A second lookup is served from memory with the same size.
        let again = cache.get_or_compile_compute(&cs, &regs(wave32), None, false).unwrap();
        assert_eq!(again.subgroup_size, want);
    }
    assert_eq!(cache.compiles.load(Ordering::Relaxed), 2);

    let gfx = CompileCache::default();
    let mesh = gfx.get_or_compile_program(&ngg_program(), None, None, false).expect("NGG program compiles");
    assert_eq!(mesh.subgroup_size, 64, "mesh stage");
    assert!(!mesh.pair.1.is_empty(), "NGG program keeps its pixel module");
    assert_eq!(gfx.get_or_compile_program(&ngg_program(), None, None, false).unwrap().subgroup_size, 64, "memory hit");
}

/// A record in the pack is returned with *its* subgroup size, not a recompiled one: the seeded
/// records say 32 where compiling the same programs today gives 64.
#[test]
fn a_warm_cache_hit_returns_the_persisted_subgroup_size_without_recompiling() {
    let _narrow = NarrowOff::pin();
    let dir = std::env::temp_dir().join(format!("hamlet-m7v3-sg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _packs = TestPackDir::set(&dir);
    let pack_id = compiler_id_for_variant(hamlet_spv::codegen_variant_for_sparse_va(false));

    let cs = NativeCompute::new(endpgm_cs(), Vec::new(), Vec::new(), Vec::new());
    let r = regs(false);
    let compiled = compile_native_compute_spirv(&endpgm_cs(), &r, None, Some(false)).unwrap();
    assert_eq!(compiled.subgroup_size, 64);
    let threads = r.threads[0] as u64 | (r.threads[1] as u64) << 21 | (r.threads[2] as u64) << 42 | (r.wave32 as u64) << 63;
    let cs_key = (KIND_COMPUTE, [cs.cs_hash, ((r.rsrc1 as u64) << 32) | r.rsrc2 as u64, threads, 0]);
    store_for_compiler_id(pack_id, cs_key, &Ok(Record { modules: vec![compiled.spirv.clone()], subgroup_size: 32 }));
    let cache = ComputeCompileCache::default();
    let hit = cache.get_or_compile_compute(&cs, &r, None, false).expect("disk hit");
    assert_eq!((hit.subgroup_size, hit.spirv.as_slice()), (32, compiled.spirv.as_slice()));
    assert_eq!((cache.compiles.load(Ordering::Relaxed), cache.disk_hits.load(Ordering::Relaxed)), (0, 1));

    let prog = ngg_program();
    let ms = prog.with_bytecode(|gs, ps| compile_native_mesh_spirv(gs, ps, NGG_DEFAULT_RSRC, None, None, Some(false))).unwrap().unwrap();
    assert_eq!(ms.subgroup_size, 64);
    let ms_key = graphics_disk_key(&prog, None, None).expect("mesh disk key");
    store_for_compiler_id(pack_id, ms_key, &Ok(Record { modules: vec![ms.first.clone(), ms.pixel.clone()], subgroup_size: 32 }));
    let gfx = CompileCache::default();
    let hit = gfx.get_or_compile_program(&prog, None, None, false).expect("disk hit");
    assert_eq!(hit.subgroup_size, 32);
    assert_eq!((hit.pair.0.as_slice(), hit.pair.1.as_slice()), (ms.first.as_slice(), ms.pixel.as_slice()));
    assert_eq!((gfx.compiles.load(Ordering::Relaxed), gfx.disk_hits.load(Ordering::Relaxed)), (0, 1));

    drop(_packs);
    let _ = std::fs::remove_dir_all(&dir);
}
