//! Pipeline-state capture: classic graphics/compute descs, the `CreatePipelineState`
//! subobject stream, ray-tracing state-object DXIL libraries, plus the
//! `ID3D12PipelineState` and generic device-child proxies.

use crate::capture::CapturedStage;
use crate::com::*;
use crate::gpu::NativeProgram;
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, iface, obj, rec};
use crate::D3D12XRuntime;
use hamlet_vk::{BlendState, GraphicsState};
use std::ffi::c_void;
use std::sync::OnceLock;

/// Hard upper bound on a single bytecode blob we are willing to read.
pub const MAX_SHADER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct PsoState {
    pub kind: &'static str,
    pub stages: Vec<(CapturedStage, u64)>,
    pub root_signature: usize,
    /// Raw RDNA 2 VS + PS and fixed-function state, when the pipeline carries native code.
    pub native: Option<NativeProgram>,
    /// Raw RDNA 2 compute program, when the pipeline is a native compute pipeline.
    pub compute: Option<crate::gpu::NativeCompute>,
    /// Set once the compute program was compiled and handed to the presenter (its dispatch
    /// registers) or skipped (the telemetry reason).
    pub compute_registered: OnceLock<Result<crate::gpu::ComputeRegs, &'static str>>,
    /// Set once the pair was compiled and handed to the presenter (`true`) or failed.
    pub registered: OnceLock<bool>,
    /// Deserialized graphics PSOs: the raw pipeline packet and metadata blobs (diagnosis:
    /// `HAMLET_3D_LOG=1` dumps them for NGG and 3D pipelines).
    pub packet: Vec<u8>,
    pub metadata: Vec<u8>,
}

impl PsoState {
    pub fn new(kind: &'static str, stages: Vec<(CapturedStage, u64)>, root_signature: usize) -> Self {
        Self { kind, stages, root_signature, ..Default::default() }
    }

    pub fn with_native(mut self, native: Option<NativeProgram>) -> Self {
        self.native = native;
        self
    }

    pub fn with_packet(mut self, packet: Vec<u8>, metadata: Vec<u8>) -> Self {
        self.packet = packet;
        self.metadata = metadata;
        self
    }

    pub fn with_compute(mut self, compute: Option<crate::gpu::NativeCompute>) -> Self {
        self.compute = compute;
        self
    }
}

/// Native compute program of a `DeserializeComputePipelineStateX` desc: the CS code plus the
/// packet and metadata blobs (the dispatch registers are decoded from them, see
/// [`crate::gpu::NativeCompute::decode`]).
///
/// # Safety
/// `desc` pointers must be null or readable for their sizes.
pub unsafe fn native_compute_from_deserialized(desc: &DeserializeComputePsoX) -> Option<crate::gpu::NativeCompute> {
    let cs = unsafe { read_bytes(desc.cs.p_gpu_instructions, desc.cs.gpu_instructions_size) }?;
    let packet = unsafe { read_bytes(desc.p_packet as *const u8, desc.packet_size) }.unwrap_or_default();
    let metadata = unsafe { read_bytes(desc.p_meta_data as *const u8, desc.meta_data_size) }.unwrap_or_default();
    let cs_metadata = unsafe { read_bytes(desc.cs.p_meta_data, desc.cs.meta_data_size) }.unwrap_or_default();
    let mut n = crate::gpu::NativeCompute::new(cs, packet, metadata, cs_metadata);
    n.cs_host = desc.cs.p_gpu_instructions as u64;
    Some(n)
}

/// Host addresses of native code `code` found inside container `hay` at host `base`.
pub fn code_host_in(base: u64, hay: &[u8], code: &[u8]) -> u64 {
    match crate::gpu::find_subslice(hay, code) {
        Some(o) if base != 0 => base + o as u64,
        _ => 0,
    }
}

/// Native VS or PS code inside one DXBC container (the `FSSM` stage record).
pub fn native_stage_from_dxbc(bytes: &[u8], want_vs: bool) -> Option<Vec<u8>> {
    use hamlet_pe::dxbc::DxbcContainer;
    use hamlet_pe::fssm::{NativeStage, extract_native_shaders};
    let c = DxbcContainer::parse(bytes)?;
    extract_native_shaders(&c)
        .into_iter()
        .find(|s| if want_vs { matches!(s.meta.stage, NativeStage::Vs) } else { matches!(s.meta.stage, NativeStage::Ps) })
        .map(|s| s.code_bytes)
}

/// Native VS / PS code inside two DXBC containers (the `FSSM` stage records).
pub fn native_from_dxbc(vs: &[u8], ps: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    Some((native_stage_from_dxbc(vs, true)?, native_stage_from_dxbc(ps, false)?))
}

/// Packet and metadata blobs of a `DeserializeGraphicsPipelineStateX` desc.
///
/// # Safety
/// `desc` pointers must be null or readable for their sizes.
pub unsafe fn deserialized_blobs(desc: &DeserializeGraphicsPsoX) -> (Vec<u8>, Vec<u8>) {
    let packet = unsafe { read_bytes(desc.p_packet as *const u8, desc.packet_size) }.unwrap_or_default();
    let metadata = unsafe { read_bytes(desc.p_meta_data as *const u8, desc.meta_data_size) }.unwrap_or_default();
    (packet, metadata)
}

unsafe fn read_bytes(p: *const u8, len: usize) -> Option<Vec<u8>> {
    (proxy::plausible_ptr(p) && len > 0 && len <= MAX_SHADER_BYTES).then(|| unsafe { std::slice::from_raw_parts(p, len) }.to_vec())
}

/// Native program of a `DeserializeGraphicsPipelineStateX` desc: `VS` / `PS`
/// `pGpuInstructions` are raw code; blend state comes from the packet (inferred).
///
/// # Safety
/// `desc` pointers must be null or readable for their sizes.
pub unsafe fn native_from_deserialized(desc: &DeserializeGraphicsPsoX) -> Option<NativeProgram> {
    let vs = unsafe { read_bytes(desc.vs.p_gpu_instructions, desc.vs.gpu_instructions_size) };
    let gs = unsafe { read_bytes(desc.gs.p_gpu_instructions, desc.gs.gpu_instructions_size) };
    if let (None, Some(gs)) = (&vs, gs) {
        // NGG: Geometry-only (depth / shadow) or Geometry + Pixel.
        if !hamlet_vk::mesh_stage_enabled() {
            return None;
        }
        let ps = unsafe { read_bytes(desc.ps.p_gpu_instructions, desc.ps.gpu_instructions_size) }.unwrap_or_default();
        let packet = unsafe { read_bytes(desc.p_packet as *const u8, desc.packet_size) }.unwrap_or_default();
        let u = |o: usize| packet.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
        let rsrc = (u(0x60), u(0x64));
        let ps_host = if ps.is_empty() { 0 } else { desc.ps.p_gpu_instructions as u64 };
        let ps_wave32 = if ps.is_empty() { None } else { crate::native_compile::ps_w32_en_from_packet(&packet, true) };
        let ps_col_format = if ps.is_empty() { 0 } else { crate::native_compile::ps_col_format_from_packet(&packet, true) };
        let ps_mask_export = if ps.is_empty() { false } else { crate::native_compile::ps_mask_export_from_packet(&packet, true) };
        let prog = NativeProgram::new_mesh(gs, ps, crate::gpu::ngg_state(&packet), rsrc)
            .with_code_hosts(desc.gs.p_gpu_instructions as u64, ps_host)
            // `SPI_PS_INPUT_ENA`: the VS/PS register block shifted by +0x54 (m6 p3i, measured:
            // `0x8802` with a pixel stage, 0 without).
            .with_ps_input_ena(if ps_host == 0 { 0 } else { u(0xAC) })
            .with_ps_wave32(ps_wave32)
            .with_ps_col_format(ps_col_format)
            .with_ps_mask_export(ps_mask_export)
            .with_cb_shader_mask(crate::gpu::packet_cb_shader_mask(&packet, true));
        if ps_col_format != 0 {
            crate::hwstate::note(|| format!("c4-col-format col_fmt={ps_col_format:#x} mesh=true ps={:016x}", prog.ps_hash));
        }
        if ps_mask_export {
            crate::hwstate::note(|| "c5-mask-export mesh=true".to_string());
        }
        return Some(prog);
    }
    let vs = vs?;
    // Vertex-only (depth/stencil-only) pipelines have no pixel stage (`ps` is empty).
    let ps = unsafe { read_bytes(desc.ps.p_gpu_instructions, desc.ps.gpu_instructions_size) }.unwrap_or_default();
    let packet = unsafe { read_bytes(desc.p_packet as *const u8, desc.packet_size) }.unwrap_or_default();
    let ps_host = if ps.is_empty() { 0 } else { desc.ps.p_gpu_instructions as u64 };
    let ps_input_ena = if ps.is_empty() { 0 } else { packet.get(0x58..0x5C).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap())) };
    let ps_wave32 = if ps.is_empty() { None } else { crate::native_compile::ps_w32_en_from_packet(&packet, false) };
    let ps_col_format = if ps.is_empty() { 0 } else { crate::native_compile::ps_col_format_from_packet(&packet, false) };
    let ps_mask_export = if ps.is_empty() { false } else { crate::native_compile::ps_mask_export_from_packet(&packet, false) };
    let prog = NativeProgram::new(vs, ps, crate::gpu::deserialized_state(&packet))
        .with_code_hosts(desc.vs.p_gpu_instructions as u64, ps_host)
        // `SPI_PS_INPUT_ENA` at +0x58 (m6 p3i, measured: `0x2` on the intro PSs, `0x8002` /
        // `0x8080` on full-screen passes; the deferred-lighting PS reads its position from v1).
        .with_ps_input_ena(ps_input_ena)
        .with_ps_wave32(ps_wave32)
        .with_ps_col_format(ps_col_format)
        .with_ps_mask_export(ps_mask_export)
        .with_cb_shader_mask(crate::gpu::packet_cb_shader_mask(&packet, false));
    if ps_col_format != 0 {
        crate::hwstate::note(|| format!("c4-col-format col_fmt={ps_col_format:#x} mesh=false ps={:016x}", prog.ps_hash));
    }
    if ps_mask_export {
        crate::hwstate::note(|| "c5-mask-export mesh=false".to_string());
    }
    Some(prog)
}

impl D3D12XRuntime {
    /// Capture one `D3D12_SHADER_BYTECODE`; returns its FNV-1a hash if non-empty.
    ///
    /// # Safety
    /// `bc.p_shader_bytecode` must be null or readable for `bc.bytecode_length` bytes.
    pub unsafe fn capture_bytecode(&self, stage: CapturedStage, bc: &ShaderBytecode) -> Option<u64> {
        if bc.p_shader_bytecode.is_null() || bc.bytecode_length == 0 || bc.bytecode_length > MAX_SHADER_BYTES {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(bc.p_shader_bytecode, bc.bytecode_length) };
        Some(self.shaders.capture(stage, bytes))
    }

    pub(crate) fn resolve_getpc_va(
        &self,
        uses_getpc: bool,
        host: u64,
        hash: u64,
        copy_code: impl FnOnce() -> Option<u64>,
    ) -> Option<u64> {
        if !uses_getpc {
            return None;
        }
        let h = if host != 0 {
            host
        } else if let Some(cached) = self.gpu.code_copy_by_hash(hash) {
            cached
        } else {
            copy_code().unwrap_or(0)
        };
        (h != 0).then(|| self.gpu.guest_va(h)).filter(|&g| g != 0)
    }

    pub(crate) fn new_pso_proxy(&self, device: *mut c_void, st: PsoState) -> *mut c_void {
        // Record every boot-created compute and graphics/mesh PSO into `pipelines.bin` +
        // `v1/code/<hash>.bin` without calling `recipes::note()` or compiling SPIR-V now, so
        // `recipes.bin` stays the fast boot-prebuild set while `pipelines.bin` captures 100% of
        // created PSOs for offline `hamlet-cli warm`. Guard on `pipelines_path().is_some()` so
        // no `guest_va` / `code_copy` runs when recipe logging is off.
        if crate::recipes::pipelines_path().is_some() {
            if let Some(native) = &st.compute
                && let Some(regs) = native.regs()
            {
                let code_va = self.resolve_getpc_va(native.cs_uses_getpc, native.cs_host, native.cs_hash, || {
                    native.with_blobs(|cs, _, _, _| self.gpu.code_copy(cs))
                });
                crate::recipes::note_compute_program(native, &regs, code_va);
            }
            if let Some(native) = &st.native {
                let vs_va = self.resolve_getpc_va(native.vs_uses_getpc, native.vs_host, native.vs_hash, || {
                    native.with_bytecode(|vs, _| self.gpu.code_copy(vs))
                });
                let ps_va = self.resolve_getpc_va(native.ps_uses_getpc, native.ps_host, native.ps_hash, || {
                    native.with_bytecode(|_, ps| self.gpu.code_copy(ps))
                });
                let _ = crate::recipes::note_graphics_program(native, vs_va, ps_va);
            }
        }
        // Recipe warm-up (m6 p3b): a PSO an earlier run drew is compiled and registered now,
        // so its Vulkan pipeline builds during loading. Unseen PSOs are enqueued on low-priority
        // background RDNA -> SPIR-V workers (compute prioritized ahead of graphics) so combat /
        // action shaders compile ahead of first use instead of stalling on draw / dispatch.
        let warm_gfx = st.native.as_ref().is_some_and(|n| crate::recipes::known(crate::recipes::graphics_key(n)));
        let warm_cs = st.compute.as_ref().is_some_and(|n| crate::recipes::known(crate::recipes::compute_key(n)));
        let gfx_dedup = st.native.as_ref().map(|n| {
            let salt = crate::gpu::ps_compile_salt(n.ps_input_ena, n.ps_wave32, n.ps_col_format, n.ps_mask_export);
            (n.vs_hash, n.ps_hash, salt)
        });
        let has_cs = st.compute.is_some();
        let p = self.new_proxy(iface::PIPELINE_STATE, "ID3D12PipelineState", PSO_VTBL.as_ptr(), device, ProxyState::Pso(st));
        if warm_gfx {
            crate::recipes::WARMUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.ensure_native_pso(p as usize);
        } else if let Some(key) = gfx_dedup
            && self.should_proactive_compile()
        {
            self.enqueue_proactive_graphics(p, key);
        }
        if warm_cs {
            crate::recipes::WARMUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let _ = self.ensure_native_compute(p as usize);
        } else if has_cs && self.should_proactive_compile() {
            self.enqueue_proactive_compute(p);
        }
        p
    }

    /// Generic `ID3D12DeviceChild`-derived proxy (root signature, query heap, command
    /// signature, state object, ...): `IUnknown` + `ID3D12Object` + `GetDevice`, every other
    /// slot logged.
    pub(crate) fn new_child_proxy(&self, device: *mut c_void, kind: &'static str, state: ProxyState) -> *mut c_void {
        self.new_proxy(iface::DEVICE_CHILD, kind, DEVICE_CHILD_VTBL.as_ptr(), device, state)
    }
}

/// `D3D12XBOX_DESERIALIZE_SHADER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeserializeShaderX {
    pub p_gpu_instructions: *const u8,
    pub gpu_instructions_size: usize,
    pub p_meta_data: *const u8,
    pub meta_data_size: usize,
}

/// `D3D12XBOX_DESERIALIZE_GRAPHICS_PIPELINE_STATE`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeserializeGraphicsPsoX {
    pub p_root_signature: *mut c_void,
    pub p_packet: *mut c_void,
    pub packet_size: usize,
    pub p_meta_data: *mut c_void,
    pub meta_data_size: usize,
    pub ps: DeserializeShaderX,
    pub vs: DeserializeShaderX,
    pub gs: DeserializeShaderX,
    pub es: DeserializeShaderX,
    pub hs: DeserializeShaderX,
    pub ls: DeserializeShaderX,
    pub fs: DeserializeShaderX,
}

/// `D3D12XBOX_DESERIALIZE_COMPUTE_PIPELINE_STATE`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeserializeComputePsoX {
    pub p_root_signature: *mut c_void,
    pub p_packet: *mut c_void,
    pub packet_size: usize,
    pub p_meta_data: *mut c_void,
    pub meta_data_size: usize,
    pub cs: DeserializeShaderX,
}

unsafe fn capture_deserialized_shader(
    rt: &D3D12XRuntime,
    stage: CapturedStage,
    sh: &DeserializeShaderX,
) -> Option<u64> {
    if !proxy::plausible_ptr(sh.p_gpu_instructions)
        || sh.gpu_instructions_size == 0
        || sh.gpu_instructions_size > MAX_SHADER_BYTES
    {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(sh.p_gpu_instructions, sh.gpu_instructions_size) };
    Some(rt.shaders.capture(stage, bytes))
}

/// Capture raw pre-compiled RDNA 2 shaders from `DeserializeGraphicsPipelineStateX`.
///
/// # Safety
/// `desc` must point to a readable `DeserializeGraphicsPsoX`.
pub unsafe fn capture_deserialized_graphics(
    rt: &D3D12XRuntime,
    desc: &DeserializeGraphicsPsoX,
) -> Vec<(CapturedStage, u64)> {
    let mut out = Vec::new();
    for (stage, sh) in [
        (CapturedStage::Pixel, &desc.ps),
        (CapturedStage::Vertex, &desc.vs),
        (CapturedStage::Geometry, &desc.gs),
        (CapturedStage::Domain, &desc.es),
        (CapturedStage::Hull, &desc.hs),
        (CapturedStage::Vertex, &desc.ls),
        (CapturedStage::Unknown, &desc.fs),
    ] {
        if let Some(h) = unsafe { capture_deserialized_shader(rt, stage, sh) } {
            out.push((stage, h));
        }
    }
    out
}

/// Capture raw pre-compiled RDNA 2 compute shader from `DeserializeComputePipelineStateX`.
///
/// # Safety
/// `desc` must point to a readable `DeserializeComputePsoX`.
pub unsafe fn capture_deserialized_compute(
    rt: &D3D12XRuntime,
    desc: &DeserializeComputePsoX,
) -> Vec<(CapturedStage, u64)> {
    let mut out = Vec::new();
    if let Some(h) = unsafe { capture_deserialized_shader(rt, CapturedStage::Compute, &desc.cs) } {
        out.push((CapturedStage::Compute, h));
    }
    out
}

/// Capture `VS`/`PS`/`DS`/`HS`/`GS` from a `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
///
/// # Safety
/// `desc` must point to a readable graphics PSO desc.
pub unsafe fn capture_graphics_desc(rt: &D3D12XRuntime, desc: &GraphicsPipelineStateDescPrefix) -> Vec<(CapturedStage, u64)> {
    let mut out = Vec::new();
    for (stage, bc) in [
        (CapturedStage::Vertex, &desc.vs),
        (CapturedStage::Pixel, &desc.ps),
        (CapturedStage::Domain, &desc.ds),
        (CapturedStage::Hull, &desc.hs),
        (CapturedStage::Geometry, &desc.gs),
    ] {
        if let Some(h) = unsafe { rt.capture_bytecode(stage, bc) } {
            out.push((stage, h));
        }
    }
    out
}

/// `(inner alignment, inner size)` of each `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` payload
/// (public `d3d12.h` x64 layouts). `None` for types this walker does not know.
pub fn subobject_layout(ty: u32) -> Option<(usize, usize)> {
    Some(match ty {
        0 => (8, 8),           // ROOT_SIGNATURE (ID3D12RootSignature*)
        1..=6 => (8, 16),      // VS PS DS HS GS CS (D3D12_SHADER_BYTECODE)
        7 => (8, 32),          // STREAM_OUTPUT
        8 => (4, 328),         // BLEND
        9 => (4, 4),           // SAMPLE_MASK
        10 => (4, 44),         // RASTERIZER
        11 => (4, 52),         // DEPTH_STENCIL
        12 => (8, 16),         // INPUT_LAYOUT
        13 | 14 | 16 => (4, 4),// IB_STRIP_CUT_VALUE, PRIMITIVE_TOPOLOGY, DEPTH_STENCIL_FORMAT
        15 => (4, 36),         // RENDER_TARGET_FORMATS
        17 => (4, 8),          // SAMPLE_DESC
        18 | 20 => (4, 4),     // NODE_MASK, FLAGS
        19 => (8, 16),         // CACHED_PSO
        21 => (4, 56),         // DEPTH_STENCIL1
        22 => (8, 24),         // VIEW_INSTANCING
        23 | 24 => (8, 16),    // AS, MS
        // Verified Xbox Series X|S subobject types 25..=29 (H1 audit fix):
        25 => (4, 32),         // PIXEL_SHADER_OPTIONS (Xbox)
        26 => (4, 24),         // DEPTH_STENCIL_OPTIONS (Xbox)
        27 => (4, 60),         // GRAPHICS_SHADER_LIMITS (Xbox)
        28 => (4, 12),         // TESSELLATION_PARAMETERS (Xbox)
        29 => (4, 24),         // COMPUTE_SHADER_LIMITS (Xbox)
        _ => return None,
    })
}

fn stream_stage(ty: u32) -> Option<CapturedStage> {
    Some(match ty {
        1 => CapturedStage::Vertex,
        2 => CapturedStage::Pixel,
        3 => CapturedStage::Domain,
        4 => CapturedStage::Hull,
        5 => CapturedStage::Geometry,
        6 => CapturedStage::Compute,
        23 => CapturedStage::Amplification,
        24 => CapturedStage::Mesh,
        _ => return None,
    })
}

#[derive(Debug, Default)]
pub struct StreamWalk {
    pub subobjects: usize,
    pub stages: Vec<(CapturedStage, u64)>,
    pub root_signature: usize,
    pub stopped_at_unknown_type: Option<u32>,
    /// VS / PS bytecode (DXBC containers) as passed.
    pub vs_bytecode: Option<Vec<u8>>,
    pub ps_bytecode: Option<Vec<u8>>,
    /// Host addresses of the two containers.
    pub vs_host: u64,
    pub ps_host: u64,
    /// BLEND / RASTERIZER / DEPTH_STENCIL(1) decoded (D3D12 defaults where absent).
    pub state: Option<GraphicsState>,
    /// Depth bias of the RASTERIZER subobject ([`crate::gpu::rasterizer_depth_bias`]).
    pub desc_bias: Option<[f32; 3]>,
    /// INPUT_LAYOUT subobject (m6 p3j: feeds the inline fetch of fetch-calling VS).
    pub input_layout: Option<Vec<crate::fetch::InputElement>>,
    /// SAMPLE_MASK subobject (type 9; m6 p3m14a Z6).
    pub sample_mask: Option<u32>,
}

impl StreamWalk {
    /// The pipeline's native program: FSSM VS + optional PS inside the DXBC containers.
    /// Allows VS-only stream PSOs (empty `ps`, m6 p3m14a Z13).
    pub fn native(&self) -> Option<NativeProgram> {
        let vc = self.vs_bytecode.as_deref()?;
        let vs = native_stage_from_dxbc(vc, true)?;
        let (ps, ps_host) = match self.ps_bytecode.as_deref() {
            Some(pc) => {
                let ps = native_stage_from_dxbc(pc, false)?;
                let h = code_host_in(self.ps_host, pc, &ps);
                (ps, h)
            }
            None => (Vec::new(), 0),
        };
        let vs = crate::fetch::resolve_vs(vs, vc, self.input_layout.as_deref());
        let vs_host = code_host_in(self.vs_host, vc, &vs);
        let mut prog = NativeProgram::new(vs, ps, self.state.unwrap_or_else(d3d12_default_state))
            .with_code_hosts(vs_host, ps_host)
            .with_desc_bias(self.desc_bias);
        if let Some(sm) = self.sample_mask {
            prog = prog.with_sample_mask(sm);
        }
        Some(prog)
    }
}

/// D3D12 defaults for a stream without BLEND / RASTERIZER / DEPTH_STENCIL subobjects:
/// opaque, back-face culling (clockwise front), depth test LESS with writes.
pub fn d3d12_default_state() -> GraphicsState {
    GraphicsState {
        blend: BlendState::OPAQUE,
        mrt_blend: [BlendState::OPAQUE; 7],
        cull_mode: 3,
        front_counter_clockwise: false,
        depth_enable: true,
        depth_write: true,
        depth_func: 2,
        ..GraphicsState::default()
    }
}

/// Walk a pipeline-state subobject stream. Each subobject is `{ u32 Type; Inner }` aligned
/// to pointer size, as the public runtime defines it.
///
/// # Safety
/// `stream` must be readable for `size` bytes.
pub unsafe fn walk_pipeline_stream(rt: &D3D12XRuntime, stream: *const u8, size: usize) -> StreamWalk {
    let mut w = StreamWalk::default();
    if stream.is_null() {
        return w;
    }
    let mut off = 0usize;
    while off + 4 <= size {
        let ty = unsafe { (stream.add(off) as *const u32).read_unaligned() };
        let Some((align, inner)) = subobject_layout(ty) else {
            w.stopped_at_unknown_type = Some(ty);
            break;
        };
        let inner_off = (off + 4).next_multiple_of(align);
        if inner_off + inner > size {
            break;
        }
        let p = unsafe { stream.add(inner_off) };
        let inner_bytes = || unsafe { std::slice::from_raw_parts(p, inner) };
        if ty == 0 {
            w.root_signature = unsafe { (p as *const usize).read_unaligned() };
        } else if let Some(stage) = stream_stage(ty) {
            let bc = unsafe { (p as *const ShaderBytecode).read_unaligned() };
            if let Some(h) = unsafe { rt.capture_bytecode(stage, &bc) } {
                w.stages.push((stage, h));
                let bytes = unsafe { read_bytes(bc.p_shader_bytecode, bc.bytecode_length) };
                match ty {
                    1 => (w.vs_bytecode, w.vs_host) = (bytes, bc.p_shader_bytecode as u64),
                    2 => (w.ps_bytecode, w.ps_host) = (bytes, bc.p_shader_bytecode as u64),
                    _ => {}
                }
            }
        } else if ty == 9 {
            let b = inner_bytes();
            if b.len() >= 4 {
                w.sample_mask = Some(u32::from_le_bytes(b[0..4].try_into().unwrap()));
            }
        } else if ty == 12 {
            let b = inner_bytes();
            let ptr = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
            let n = u32::from_le_bytes(b[8..12].try_into().unwrap());
            w.input_layout = unsafe { crate::fetch::read_input_layout(ptr as *const u8, n) };
        } else if matches!(ty, 8 | 10 | 11 | 21) {
            let st = w.state.get_or_insert_with(d3d12_default_state);
            match ty {
                8 => crate::gpu::apply_blend_desc(st, inner_bytes()),
                10 => {
                    crate::gpu::apply_rasterizer(st, inner_bytes());
                    w.desc_bias = crate::gpu::rasterizer_depth_bias(inner_bytes());
                    crate::hwstate::note(|| format!("stream {}", crate::hwstate::rasterizer_key(inner_bytes()).unwrap_or_default()));
                }
                _ => {
                    crate::gpu::apply_depth_stencil(st, inner_bytes());
                    if ty == 21 {
                        crate::hwstate::note(|| format!("stream {}", crate::hwstate::depth_stencil_key(inner_bytes()).unwrap_or_default()));
                    }
                }
            }
        }
        w.subobjects += 1;
        off = (inner_off + inner).next_multiple_of(8);
    }
    w
}

/// `D3D12_STATE_OBJECT_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StateObjectDesc {
    pub ty: u32,
    pub num_subobjects: u32,
    pub p_subobjects: *const StateSubobject,
}

/// `D3D12_STATE_SUBOBJECT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StateSubobject {
    pub ty: u32,
    pub p_desc: *const c_void,
}

pub const STATE_SUBOBJECT_TYPE_DXIL_LIBRARY: u32 = 5;

/// Capture every DXIL library in a ray-tracing / work-graph state object.
///
/// # Safety
/// `desc` must point to a readable state-object desc.
pub unsafe fn capture_state_object(rt: &D3D12XRuntime, desc: &StateObjectDesc) -> Vec<(CapturedStage, u64)> {
    let mut out = Vec::new();
    if desc.p_subobjects.is_null() {
        return out;
    }
    for i in 0..desc.num_subobjects.min(4096) as usize {
        let so = unsafe { *desc.p_subobjects.add(i) };
        if so.ty == STATE_SUBOBJECT_TYPE_DXIL_LIBRARY && !so.p_desc.is_null() {
            // D3D12_DXIL_LIBRARY_DESC begins with its D3D12_SHADER_BYTECODE.
            let bc = unsafe { *(so.p_desc as *const ShaderBytecode) };
            if let Some(h) = unsafe { rt.capture_bytecode(CapturedStage::Unknown, &bc) } {
                out.push((CapturedStage::Unknown, h));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// ID3D12PipelineState (17 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(pso_unimpl_slot, pso_named_slot, iface::PIPELINE_STATE);

unsafe extern "system" fn pso_get_cached_blob(this: *mut c_void, pp_blob: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "GetCachedBlob") };
    if pp_blob.is_null() {
        return E_POINTER;
    }
    let o = unsafe { obj(this) };
    let mut bytes = b"HAMLETPSO\0\0\0".to_vec();
    if let ProxyState::Pso(p) = &o.state {
        for (_, h) in &p.stages {
            bytes.extend_from_slice(&h.to_le_bytes());
        }
    }
    let rt = unsafe { &*o.header.runtime };
    unsafe { *pp_blob = rt.create_blob(bytes) };
    S_OK
}

pub static PSO_VTBL: RawVtbl<17> = {
    let mut t = fallback_slots!(pso_unimpl_slot, 17);
    proxy::fill_device_child(&mut t);
    t[8] = pso_get_cached_blob as *const ();
    RawVtbl(t)
};

// ---------------------------------------------------------------------------------------------
// Generic ID3D12DeviceChild (24 slots)
// ---------------------------------------------------------------------------------------------

define_fallback!(child_unimpl_slot, child_named_slot, iface::DEVICE_CHILD);

pub static DEVICE_CHILD_VTBL: RawVtbl<24> = {
    let mut t = fallback_slots!(child_unimpl_slot, 24);
    proxy::fill_device_child(&mut t);
    RawVtbl(t)
};
