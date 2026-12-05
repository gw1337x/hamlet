//! Milestone 6 phase 3M-10: clean-room RDNA 2 `BvhIntersectRay` / `Bvh64IntersectRay` lowering
//! unit tests (synthetic forms + all 13 captured RT compute shaders + non-BVH byte identity).

use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::*;
use std::path::Path;

fn cs_opts(use_page_table: bool) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(
            ShaderStage::Compute,
            0xC0 << 12,
            (6 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 11) | (16 << 15),
            true,
        )),
        use_page_table,
        code_va: Some(0x1000_0000),
        local_size: [8, 4, 1],
        ..Default::default()
    }
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        n += usize::from((words[i] & 0xFFFF) as u16 == opcode);
        i += wc.max(1);
    }
    n
}

fn count_non_straddle_fns(words: &[u32]) -> usize {
    // Count `main` (referenced by `OpEntryPoint`) plus the software BVH traversal helper
    // (uniquely takes `f32` ray parameters; straddle / fallback / typed helpers only take
    // `u64`/`u32` parameters).
    let mut entry_fn = 0u32;
    let mut f32_ty = 0u32;
    let mut i = 5;
    while i < words.len() {
        let wc = ((words[i] >> 16) as usize).max(1);
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_ENTRY_POINT && i + 2 < words.len() {
            entry_fn = words[i + 2];
        } else if op == OP_TYPE_FLOAT && i + 2 < words.len() && words[i + 2] == 32 {
            f32_ty = words[i + 1];
        }
        i += wc;
    }
    let mut n = 0;
    i = 5;
    while i < words.len() {
        let wc = ((words[i] >> 16) as usize).max(1);
        if (words[i] & 0xFFFF) as u16 == OP_FUNCTION && i + 2 < words.len() {
            let fn_id = words[i + 2];
            let mut j = i + wc;
            let mut has_f32_param = false;
            while j < words.len() && (words[j] & 0xFFFF) as u16 == OP_FUNCTION_PARAMETER {
                if f32_ty != 0 && words.get(j + 1) == Some(&f32_ty) {
                    has_f32_param = true;
                }
                j += ((words[j] >> 16) as usize).max(1);
            }
            if fn_id == entry_fn || has_f32_param {
                n += 1;
            }
        }
        i += wc;
    }
    n
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if (words[i] & 0xFFFF) as u16 == OP_CAPABILITY && words.get(i + 1) == Some(&cap) {
            return true;
        }
        i += wc.max(1);
    }
    false
}

#[test]
fn bvh_intersect_ray_32_and_64_nsa_and_a16_validate_cleanly() {
    let cases = [
        ("bvh32_nsa_fp32", MimgOp::BvhIntersectRay, 3u8, false),
        ("bvh32_seq_fp32", MimgOp::BvhIntersectRay, 0u8, false),
        ("bvh32_nsa_a16", MimgOp::BvhIntersectRay, 2u8, true),
        ("bvh64_nsa_fp32", MimgOp::Bvh64IntersectRay, 3u8, false),
        ("bvh64_nsa_a16", MimgOp::Bvh64IntersectRay, 2u8, true),
    ];
    for (name, op, nsa_dwords, a16) in cases {
        let mut a = RdnaAssembler::new();
        a.inst(Inst::Mimg(MimgInst {
            op,
            vdata: 20,
            vaddr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0],
            nsa_dwords,
            srsrc: 4,
            ssamp: 0,
            dmask: 0xF,
            dim: MimgDim::D1,
            unrm: true,
            glc: false,
            slc: false,
            dlc: false,
            r128: true,
            tfe: false,
            lwe: false,
            a16,
            d16: false,
        }));
        a.s_endpgm();
        let words = a.finish();
        for pt in [false, true] {
            let compiled = compile_rdna_to_spirv(&words, &cs_opts(pt))
                .unwrap_or_else(|e| panic!("{name} (pt={pt}) compile failed: {e}"));
            assert!(
                !compiled.uses_ray_query,
                "{name}: must NOT emit RayQueryKHR"
            );
            assert!(
                !has_cap(&compiled.spirv, CAP_RAY_QUERY_KHR),
                "{name}: SPIR-V must NOT declare RayQueryKHR"
            );
            assert_eq!(
                count_op(&compiled.spirv, OP_FUNCTION),
                2,
                "{name}: expected helper + main"
            );
            assert_eq!(
                count_op(&compiled.spirv, OP_FUNCTION_CALL),
                1,
                "{name}: expected 1 call to BVH helper"
            );
            validate_spirv(&compiled.spirv)
                .unwrap_or_else(|e| panic!("{name} (pt={pt}) spirv-val failed:\n{e}"));
        }
    }
}

#[test]
fn bvh_multiple_sites_share_single_helper_function() {
    let mut a = RdnaAssembler::new();
    for vdata in [20u8, 24, 28] {
        a.inst(Inst::Mimg(MimgInst {
            op: MimgOp::BvhIntersectRay,
            vdata,
            vaddr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0],
            nsa_dwords: 3,
            srsrc: 4,
            ssamp: 0,
            dmask: 0xF,
            dim: MimgDim::D1,
            unrm: true,
            glc: false,
            slc: false,
            dlc: false,
            r128: true,
            tfe: false,
            lwe: false,
            a16: false,
            d16: false,
        }));
    }
    a.s_endpgm();
    let compiled = compile_rdna_to_spirv(&a.finish(), &cs_opts(true)).unwrap();
    validate_spirv(&compiled.spirv).unwrap();
    assert_eq!(count_op(&compiled.spirv, OP_FUNCTION), 2);
    assert_eq!(count_op(&compiled.spirv, OP_FUNCTION_CALL), 3);
}

#[test]
fn non_bvh_shader_emits_zero_extra_functions_or_ids() {
    let mut a = RdnaAssembler::new();
    a.vop1(VectorAlu1Op::MovB32, 0, Operand::Sgpr(0));
    a.vop2(VectorAlu2Op::AddF32, 1, Operand::Vgpr(0), 0);
    a.vop2(VectorAlu2Op::MulF32, 2, Operand::Vgpr(1), 1);
    a.s_endpgm();
    let compiled = compile_rdna_to_spirv(&a.finish(), &cs_opts(true)).unwrap();
    validate_spirv(&compiled.spirv).unwrap();
    assert_eq!(count_op(&compiled.spirv, OP_FUNCTION), 1);
    assert_eq!(count_op(&compiled.spirv, OP_FUNCTION_CALL), 0);
    assert!(!has_cap(&compiled.spirv, CAP_RAY_QUERY_KHR));
}

#[test]
fn captured_13_rt_compute_shaders_compile_and_validate() {
    let dir = Path::new(r"D:\gw\hamlet\runtime-data\m6p2b\shaders");
    if !dir.exists() {
        return;
    }
    let hashes = [
        "f54b0bce31dfbd4c",
        "601c3a8ff530bf6c",
        "7d5f72971c898c6e",
        "f98ee4534ec1c14f",
        "efd137c8056c2482",
        "fdf69d58bbff812d",
        "d0bb8cb2880ced15",
        "dfb25cc7fdbdc232",
        "116fd3757db0d910",
        "3031904c6d23b36c",
        "3c3315fa2636d223",
        "3e8b069125371bff",
        "d02dc6758ed54b24",
    ];
    for h in hashes {
        let path = dir.join(format!("Compute_{h}.bin"));
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let compiled = compile_rdna_to_spirv(&words, &cs_opts(true))
            .unwrap_or_else(|e| panic!("compile Compute_{h}.bin failed: {e}"));
        assert!(
            !compiled.uses_ray_query && !has_cap(&compiled.spirv, CAP_RAY_QUERY_KHR),
            "Compute_{h}.bin must not declare RayQueryKHR"
        );
        assert_eq!(
            count_non_straddle_fns(&compiled.spirv),
            2,
            "Compute_{h}.bin should have 1 BVH helper + main (excluding cold straddle helpers)"
        );
        assert!(
            count_op(&compiled.spirv, OP_FUNCTION_CALL) >= 1,
            "Compute_{h}.bin should call BVH helper"
        );
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("spirv-val Compute_{h}.bin failed:\n{e}"));
    }
}

#[test]
fn captured_bvh64_shaders_lift_to_ray_query_and_validate() {
    let dir = Path::new(r"D:\gw\hamlet\runtime-data\m7v2\cache-m7v2\v1\code");
    if !dir.exists() {
        return;
    }
    let cases: [(&str, usize); 7] = [
        ("f98ee4534ec1c14f", 2),
        ("643e06ec9426f6a5", 3),
        ("fdf69d58bbff812d", 5),
        ("efd137c8056c2482", 8),
        ("dfb25cc7fdbdc232", 8),
        ("d0bb8cb2880ced15", 4),
        ("7d5f72971c898c6e", 7),
    ];
    struct ResetHwRt;
    impl Drop for ResetHwRt {
        fn drop(&mut self) {
            crate::set_hw_rt_override(None);
        }
    }
    crate::set_hw_rt_override(Some(true));
    let _reset = ResetHwRt;
    let mut tested = 0usize;
    for (h, expected_loops) in cases {
        let path = dir.join(format!("{h}.bin"));
        if !path.exists() {
            continue;
        }
        tested += 1;
        let bytes = std::fs::read(&path).unwrap();
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut opts = cs_opts(true);
        opts.code_va = Some(0x1_0000_0000);
        let compiled = compile_rdna_to_spirv(&words, &opts)
            .unwrap_or_else(|e| panic!("compile {h}.bin failed: {e}"));
        let n_init = count_op(&compiled.spirv, OP_RAY_QUERY_INITIALIZE_KHR);
        let n_fn = count_non_straddle_fns(&compiled.spirv);
        eprintln!(
            "[hw-rt-lift] {h}: loops={n_init}/{expected_loops} cfg={:?} words={} funcs={n_fn} rq={}",
            compiled.cfg_class,
            compiled.spirv.len(),
            compiled.uses_ray_query,
        );
        assert!(
            compiled.uses_ray_query && n_init == expected_loops && n_fn == 1,
            "{h}: expected {expected_loops} lifted loops & 1 non-straddle func, got init={n_init} fn={n_fn} rq={}",
            compiled.uses_ray_query
        );
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("spirv-val failed for lifted {h}.bin: {e}"));
    }
    assert_eq!(tested, cases.len(), "expected all 7 captured Bvh64 shaders in {}", dir.display());
}

#[test]
fn captured_bvh32_shaders_lift_to_ray_query_and_validate() {
    let dir = Path::new(r"D:\gw\hamlet\runtime-data\m6p3h\cache\v1\code");
    if !dir.exists() {
        return;
    }
    let cases: [(&str, usize); 6] = [
        ("116fd3757db0d910", 4),
        ("3031904c6d23b36c", 2),
        ("3c3315fa2636d223", 5),
        ("3e8b069125371bff", 3),
        ("601c3a8ff530bf6c", 1),
        ("f54b0bce31dfbd4c", 1),
    ];
    struct ResetHwRt;
    impl Drop for ResetHwRt {
        fn drop(&mut self) {
            crate::set_hw_rt_override(None);
        }
    }
    crate::set_hw_rt_override(Some(true));
    let _reset = ResetHwRt;
    let mut tested = 0usize;
    for (h, expected_loops) in cases {
        let path = dir.join(format!("{h}.bin"));
        if !path.exists() {
            continue;
        }
        tested += 1;
        let bytes = std::fs::read(&path).unwrap();
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut opts = cs_opts(true);
        opts.code_va = Some(0x1_0000_0000);
        let compiled = compile_rdna_to_spirv(&words, &opts)
            .unwrap_or_else(|e| panic!("compile {h}.bin failed: {e}"));
        let n_init = count_op(&compiled.spirv, OP_RAY_QUERY_INITIALIZE_KHR);
        let n_fn = count_non_straddle_fns(&compiled.spirv);
        eprintln!(
            "[hw-rt-lift-bvh32] {h}: loops={n_init}/{expected_loops} cfg={:?} words={} funcs={n_fn} rq={}",
            compiled.cfg_class,
            compiled.spirv.len(),
            compiled.uses_ray_query,
        );
        assert!(
            compiled.uses_ray_query && n_init == expected_loops && n_fn == 1,
            "{h}: expected {expected_loops} lifted loops & 1 non-straddle func, got init={n_init} fn={n_fn} rq={}",
            compiled.uses_ray_query
        );
        validate_spirv(&compiled.spirv)
            .unwrap_or_else(|e| panic!("spirv-val failed for lifted {h}.bin: {e}"));
    }
    assert_eq!(tested, cases.len(), "expected all 6 captured Bvh32 shaders in {}", dir.display());
}
