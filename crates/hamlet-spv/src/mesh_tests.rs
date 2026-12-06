//! Milestone 6 phase 3A-3: RDNA 2 NGG primitive shaders lowered to `MeshEXT`. Every module must
//! pass `spirv-val --target-env vulkan1.4` and have exactly one `OpSetMeshOutputsEXT`, exactly
//! one `OpControlBarrier`, and no store to an `Output` variable before `OpSetMeshOutputsEXT`.

use crate::spv_defs::*;
use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use hamlet_rdna::kernels::{NggTriangle, kernel_ngg_triangle};

const NGG_RSRC1: u32 = 0x022c_0343;
const NGG_RSRC2: u32 = 0x0009_0022;

pub(crate) fn mesh_opts(code_va: Option<u64>) -> CompileOptions {
    CompileOptions {
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, NGG_RSRC1, NGG_RSRC2, false)),
        use_page_table: true,
        lds_bytes: 16 * 1024,
        code_va,
        ..Default::default()
    }
}

pub(crate) fn spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        out.push(((words[i] & 0xFFFF) as u16, words[i + 1..i + len].to_vec()));
        i += len;
    }
    out
}

/// Structural rules of the mesh lowering (see the module docs).
fn check_mesh_structure(name: &str, words: &[u32]) {
    let insts = spv_insts(words);
    let count = |op: u16| insts.iter().filter(|(o, _)| *o == op).count();
    assert_eq!(count(OP_SET_MESH_OUTPUTS_EXT), 1, "{name}: OpSetMeshOutputsEXT count");
    // Startup barrier + either the single outer phase barrier (2) or linear per-phase + epilogue
    // barriers (>= 2, eliminating the outer phase loop).
    assert!(count(OP_CONTROL_BARRIER) >= 2, "{name}: OpControlBarrier count");
    assert!(
        insts.iter().any(|(o, ops)| *o == OP_ENTRY_POINT && ops[0] == EXEC_MODEL_MESH_EXT),
        "{name}: MeshEXT entry point"
    );
    for mode in [EXEC_MODE_OUTPUT_VERTICES, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, EXEC_MODE_OUTPUT_TRIANGLES_EXT] {
        assert!(insts.iter().any(|(o, ops)| *o == OP_EXECUTION_MODE && ops[1] == mode), "{name}: execution mode {mode}");
    }
    // Output variables and every pointer derived from them.
    let mut output: std::collections::HashSet<u32> =
        insts.iter().filter(|(o, ops)| *o == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_OUTPUT).map(|(_, ops)| ops[1]).collect();
    for (o, ops) in &insts {
        if *o == OP_ACCESS_CHAIN && output.contains(&ops[2]) {
            output.insert(ops[1]);
        }
    }
    let set_at = insts.iter().position(|(o, _)| *o == OP_SET_MESH_OUTPUTS_EXT).unwrap();
    for (i, (o, ops)) in insts.iter().enumerate() {
        if *o == OP_STORE && output.contains(&ops[0]) {
            assert!(i > set_at, "{name}: Output store before OpSetMeshOutputsEXT");
        }
    }
}

fn compile_checked(name: &str, words: &[u32], code_va: Option<u64>) -> Vec<u32> {
    let c = compile_rdna_to_spirv(words, &mesh_opts(code_va)).unwrap_or_else(|e| panic!("{name}: compile failed: {e}"));
    validate_spirv(&c.spirv).unwrap_or_else(|e| panic!("{name}: spirv-val failed:\n{e}"));
    check_mesh_structure(name, &c.spirv);
    c.spirv
}

/// (a) depth-only NGG shader (pos0 + prim), the title's skeleton with 3 barrier sites per wave.
#[test]
fn ngg_depth_only_compiles_to_valid_mesh_shader() {
    let spirv = compile_checked("ngg-depth", &kernel_ngg_triangle(NggTriangle { params: 0, clip: false }), None);
    let insts = spv_insts(&spirv);
    assert!(insts.iter().any(|(o, ops)| *o == OP_CAPABILITY && ops[0] == CAP_MESH_SHADING_EXT));
    assert!(!insts.iter().any(|(o, ops)| *o == OP_CAPABILITY && ops[0] == CAP_CLIP_DISTANCE), "no clip distance without pos1");
    // The builtin block carries Position only; triangle indices are declared.
    assert!(insts.iter().any(|(o, ops)| *o == OP_DECORATE && ops.get(2) == Some(&BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT)));
}

/// (b) 4 params + one clip distance (`pos1`, en = 1).
#[test]
fn ngg_params_and_clip_distance_compile_to_valid_mesh_shader() {
    let spirv = compile_checked("ngg-params-clip", &kernel_ngg_triangle(NggTriangle { params: 4, clip: true }), None);
    let insts = spv_insts(&spirv);
    assert!(insts.iter().any(|(o, ops)| *o == OP_CAPABILITY && ops[0] == CAP_CLIP_DISTANCE));
    let locations: Vec<u32> = insts.iter().filter(|(o, ops)| *o == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION)).map(|(_, ops)| ops[2]).collect();
    for l in 0..4 {
        assert!(locations.contains(&l), "param{l} output: {locations:?}");
    }
    assert!(insts.iter().any(|(o, ops)| *o == OP_MEMBER_DECORATE && ops.get(3) == Some(&BUILTIN_CLIP_DISTANCE)));
}

/// `s_sendmsg` other than `GS_ALLOC_REQ` is rejected in the mesh stage; `GS_ALLOC_REQ` is kept
/// through the IR (it used to be dropped as a scheduling hint).
#[test]
fn ngg_unknown_sendmsg_is_an_error_and_alloc_is_kept() {
    use hamlet_rdna::enc::RdnaAssembler;
    use hamlet_rdna::{Inst, SoppHintOp};
    let mut a = RdnaAssembler::new();
    a.inst(Inst::SoppHint { op: SoppHintOp::SendMsg, simm16: 3 });
    a.s_endpgm();
    let words = a.finish();
    assert!(compile_rdna_to_spirv(&words, &mesh_opts(None)).is_err(), "GS_DONE has no mesh lowering");
    let ir = hamlet_ir::lower_program(&hamlet_rdna::decode_program(&kernel_ngg_triangle(NggTriangle { params: 0, clip: false })).unwrap(), &mesh_opts(None)).unwrap();
    let sends = ir.blocks.iter().flat_map(|b| &b.insts).filter(|d| matches!(d.op, Inst::SoppHint { op: SoppHintOp::SendMsg, .. })).count();
    assert_eq!(sends, 1);
    // Every barrier ends its block in the mesh stage.
    for b in &ir.blocks {
        if let Some(i) = b.insts.iter().position(|d| matches!(d.op, Inst::Barrier)) {
            assert_eq!(i, b.insts.len() - 1, "barrier must end block {}", b.id);
        }
    }
}

/// Mesh LDS is capped by the device's 32 KiB (`maxMeshSharedMemorySize`), never rejected.
#[test]
fn mesh_lds_is_clamped_to_the_device_limit() {
    let mut o = mesh_opts(None);
    o.lds_bytes = 65_536;
    let c = compile_rdna_to_spirv(&kernel_ngg_triangle(NggTriangle { params: 1, clip: false }), &o).unwrap();
    assert!(c.lds_bytes <= hamlet_ir::MESH_LDS_LIMIT_BYTES, "{}", c.lds_bytes);
    validate_spirv(&c.spirv).unwrap();
}

/// The dumped title corpus (when present on this machine): a sample of every 25th NGG blob
/// compiles, validates and has the mesh structure (the full census is
/// `hamlet-cli compile-shaders <dir> --only Geometry --code-va <hex>`).
#[test]
fn ngg_corpus_sample_compiles_and_validates() {
    let dir = std::path::Path::new(r"D:\gw\hamlet\runtime-data\m6p2b\shaders");
    let Ok(rd) = std::fs::read_dir(dir) else {
        eprintln!("corpus not present, skipped");
        return;
    };
    let mut files: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("Geometry_"))).collect();
    files.sort();
    let mut n = 0;
    for p in files.iter().step_by(25) {
        let bytes = std::fs::read(p).unwrap();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        compile_checked(&p.display().to_string(), &words, Some(0x1000_0000));
        n += 1;
    }
    eprintln!("{n} NGG corpus shaders checked");
    assert!(n == 0 || n >= 100, "sample size {n}");
}

/// M7-V3 ticket 03: the compile result reports the `MeshExportPlan` of every mesh shader
/// (reported only; the staged lowering is unchanged) and none for other stages.
#[test]
fn compile_result_reports_the_mesh_export_plan() {
    let c = compile_rdna_to_spirv(&kernel_ngg_triangle(NggTriangle { params: 1, clip: false }), &mesh_opts(None)).unwrap();
    assert_eq!(c.mesh_export_plan, Some(hamlet_ir::MeshExportPlan::Direct { alloc_phase: 2 }));

    let cs = compile_rdna_to_spirv(&hamlet_rdna::kernels::kernel_lds_reduction(), &CompileOptions { lds_bytes: 1024, ..Default::default() }).unwrap();
    assert_eq!(cs.mesh_export_plan, None);
}
