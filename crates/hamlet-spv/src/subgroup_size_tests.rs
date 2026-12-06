//! M7-V3 ticket 02: every compiled module reports the subgroup size its pipeline must request
//! (`CompiledShader::subgroup_size`: 64 or 32, 0 = don't care). Until narrowing lands, compute
//! reports the guest wave size and mesh reports 64 (spec Decision 2).

use crate::{compile_rdna_to_spirv, validate_spirv};
use hamlet_ir::{CompileOptions, MESH_LOCAL_SIZE, ShaderAbi, ShaderStage};
use hamlet_rdna::enc::RdnaAssembler;
use hamlet_rdna::kernels::{self, NggTriangle};

fn endpgm_only() -> Vec<u32> {
    let mut a = RdnaAssembler::new();
    a.s_endpgm();
    a.finish()
}

fn subgroup_size_of(words: &[u32], opts: &CompileOptions) -> u32 {
    let c = compile_rdna_to_spirv(words, opts).expect("compiles");
    validate_spirv(&c.spirv).expect("spirv-val");
    c.subgroup_size
}

fn compute_opts(wave32: bool) -> CompileOptions {
    CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Compute, 0, 16 << 1, wave32)),
        use_page_table: true,
        ..Default::default()
    }
}

#[test]
fn compute_reports_the_guest_wave_size() {
    assert_eq!(subgroup_size_of(&endpgm_only(), &compute_opts(false)), 64, "guest wave64 compute");
    assert_eq!(subgroup_size_of(&endpgm_only(), &compute_opts(true)), 32, "guest wave32 compute");
    // Fixed Milestone 1 ABI (no hardware ABI): wave64 compute.
    let m1 = CompileOptions { shader_id: 1, ..Default::default() };
    assert_eq!(subgroup_size_of(&kernels::kernel_wave64_ops(), &m1), 64, "M1 ABI compute");
}

#[test]
fn mesh_reports_wave64() {
    let opts = CompileOptions {
        local_size: [MESH_LOCAL_SIZE, 1, 1],
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Mesh, 0x022c_0343, 0x0009_0022, false)),
        use_page_table: true,
        lds_bytes: 16 * 1024,
        ..Default::default()
    };
    let gs = kernels::kernel_ngg_triangle(NggTriangle { params: 1, clip: false });
    assert_eq!(subgroup_size_of(&gs, &opts), 64);
}

#[test]
fn vertex_and_pixel_stages_do_not_request_a_size() {
    let vs = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Vertex, 0, 16 << 1, false)),
        use_page_table: true,
        ..Default::default()
    };
    assert_eq!(subgroup_size_of(&endpgm_only(), &vs), 0, "vertex");
    let ps = CompileOptions {
        abi: Some(ShaderAbi::from_pgm_rsrc(ShaderStage::Pixel, 0, 16 << 1, false).with_ps_input_ena(0x2)),
        use_page_table: true,
        ..Default::default()
    };
    assert_eq!(subgroup_size_of(&endpgm_only(), &ps), 0, "pixel");
}
