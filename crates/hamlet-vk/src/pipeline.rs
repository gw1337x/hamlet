//! Compiled graphics pipelines: D3D12 fixed-function state -> Vulkan, the per-pass pipeline
//! build, and the RECTLIST expansion geometry shader.
//!
//! ## RECTLIST (`D3D_PRIMITIVE_TOPOLOGY` 17)
//! A console rectangle list sends three corners per rectangle; the fourth is opposite the
//! right-angle corner `r`: `a + b - r` for the position and for every interpolated attribute.
//! The intro draws put the right angle at `v1` (fourth `v0 + v2 - v1`); the deferred-lighting
//! tiles (m6 p3i) put it at `v0` (`(x0, y0), (x0, y1), (x1, y0)`), so the stage picks `r` per
//! primitive. Vulkan has no such primitive, so a pipeline built for topology 17 inserts a
//! geometry stage ([`rect_list_geometry_shader`]) that emits the 4-vertex strip `r, a, b, v3`
//! (`a`, `b` the next corners in input order): its triangles are `(r, a, b)` (a rotation of
//! the input, same winding) and `(b, a, v3)` (same winding by the strip rule), so culling sees
//! the rectangle as the console does and the title's vertex shaders run unmodified.

use crate::spirv::Module;
use anyhow::{Context, Result, bail};
use ash::vk;
use std::ffi::CStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const ENTRY_MAIN: &CStr = c"main";

/// `D3D12_RENDER_TARGET_BLEND_DESC` (RT0) as the D3D12 enum values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    pub enable: bool,
    /// `D3D12_BLEND` (1 = ZERO, 2 = ONE, 5 = SRC_ALPHA, 6 = INV_SRC_ALPHA, ...).
    pub src: u8,
    pub dst: u8,
    /// `D3D12_BLEND_OP` (1 = ADD .. 5 = MAX).
    pub op: u8,
    pub src_alpha: u8,
    pub dst_alpha: u8,
    pub op_alpha: u8,
    /// `D3D12_COLOR_WRITE_ENABLE` bits (R = 1, G = 2, B = 4, A = 8).
    pub write_mask: u8,
}

impl BlendState {
    /// Blending off, all channels written.
    pub const OPAQUE: BlendState =
        BlendState { enable: false, src: 2, dst: 1, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, write_mask: 0xF };
    /// Straight alpha blending (`SRC_ALPHA, INV_SRC_ALPHA`; alpha `ONE, INV_SRC_ALPHA`).
    pub const ALPHA: BlendState =
        BlendState { enable: true, src: 5, dst: 6, op: 1, src_alpha: 2, dst_alpha: 6, op_alpha: 1, write_mask: 0xF };
}

/// One face of `D3D12_DEPTH_STENCILOP_DESC`, as D3D12 enum values (`D3D12_STENCIL_OP`
/// 1 = KEEP .. 8 = DECR; `func` a `D3D12_COMPARISON_FUNC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: u8,
    pub depth_fail: u8,
    pub pass: u8,
    pub func: u8,
}

impl StencilFace {
    /// KEEP everywhere, ALWAYS passes.
    pub const KEEP: StencilFace = StencilFace { fail: 1, depth_fail: 1, pass: 1, func: 8 };
}

/// Fixed-function state of one compiled pipeline, in D3D12 terms.
///
/// `Debug` is written by hand: its text is part of the recipe key of a program
/// (`hamlet-d3d12x` `recipes::graphics_key`), so fields added after m6 p3lb are printed only
/// when they are not at their default. A state without them keeps its recorded key.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphicsState {
    /// Render target 0 (and every target unless `independent_blend`).
    pub blend: BlendState,
    /// Render targets 1..7 when `independent_blend` is set.
    pub mrt_blend: [BlendState; 7],
    pub independent_blend: bool,
    /// `D3D12_CULL_MODE`: 1 = NONE, 2 = FRONT, 3 = BACK, 4 = FRONT_AND_BACK (GFX10 cull-both).
    pub cull_mode: u8,
    pub front_counter_clockwise: bool,
    pub depth_enable: bool,
    pub depth_write: bool,
    /// `D3D12_COMPARISON_FUNC`: 1 = NEVER .. 8 = ALWAYS.
    pub depth_func: u8,
    /// `DepthClipEnable`; `false` clamps depth instead (`depthClamp`).
    pub depth_clip: bool,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub stencil_front: StencilFace,
    pub stencil_back: StencilFace,
    /// Polygon offset with dynamic values (`RSSetDepthBiasX`, m6 p3lb). Set only for
    /// pipelines registered after the title first asked for a non-zero bias: until then the
    /// hardware bias is zero and the pipeline is identical to one without it. Also set for a
    /// pipeline whose D3D12 rasterizer desc carries a non-zero bias (m6 p3m12): the values are
    /// dynamic state, recorded as [`crate::frame::RecordedCmd::SetDepthBias`] when the PSO is bound.
    pub depth_bias: bool,
    /// Depth-bounds test (`DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE`, `DepthBoundsTestEnable` of a
    /// `D3D12_DEPTH_STENCIL_DESC1`; m6 p3m12). The bounds are dynamic state
    /// ([`crate::frame::RecordedCmd::SetDepthBounds`], `0.0..=1.0` until set).
    pub depth_bounds: bool,
    /// Polygon fill mode (`PA_SU_SC_MODE_CNTL.POLY_MODE` / `D3D12_FILL_MODE`, m6 p3m16):
    /// `0` = FILL (default), `1` = LINE, `2` = POINT.
    pub polygon_mode: u8,
    /// `PA_CL_CLIP_CNTL.DX_RASTERIZATION_KILL` (bit 22, m6 p3m16): discard all primitives before
    /// rasterization (`rasterizerDiscardEnable`).
    pub rasterizer_discard: bool,
    /// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` (bit 12, m6 p3m19): HLSL `[earlydepthstencil]`.
    /// Injects `OpExecutionMode EarlyFragmentTests` into the fragment module so depth/stencil
    /// testing runs before fragment UAV writes/atomics.
    pub depth_before_shader: bool,
}

impl std::fmt::Debug for GraphicsState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("GraphicsState");
        d.field("blend", &self.blend)
            .field("mrt_blend", &self.mrt_blend)
            .field("independent_blend", &self.independent_blend)
            .field("cull_mode", &self.cull_mode)
            .field("front_counter_clockwise", &self.front_counter_clockwise)
            .field("depth_enable", &self.depth_enable)
            .field("depth_write", &self.depth_write)
            .field("depth_func", &self.depth_func)
            .field("depth_clip", &self.depth_clip)
            .field("stencil_enable", &self.stencil_enable)
            .field("stencil_read_mask", &self.stencil_read_mask)
            .field("stencil_write_mask", &self.stencil_write_mask)
            .field("stencil_front", &self.stencil_front)
            .field("stencil_back", &self.stencil_back)
            .field("depth_bias", &self.depth_bias);
        if self.depth_bounds {
            d.field("depth_bounds", &self.depth_bounds);
        }
        if self.polygon_mode != 0 {
            d.field("polygon_mode", &self.polygon_mode);
        }
        if self.rasterizer_discard {
            d.field("rasterizer_discard", &self.rasterizer_discard);
        }
        if self.depth_before_shader {
            d.field("depth_before_shader", &self.depth_before_shader);
        }
        d.finish()
    }
}

impl Default for GraphicsState {
    /// The state pipelines registered without one get: alpha blending, no culling, no depth.
    fn default() -> Self {
        Self {
            blend: BlendState::ALPHA,
            mrt_blend: [BlendState::ALPHA; 7],
            independent_blend: false,
            cull_mode: 1,
            front_counter_clockwise: false,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_clip: true,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            stencil_front: StencilFace::KEEP,
            stencil_back: StencilFace::KEEP,
            depth_bias: false,
            depth_bounds: false,
            polygon_mode: 0,
            rasterizer_discard: false,
            depth_before_shader: false,
        }
    }
}

/// Size of [`GraphicsState::to_bytes`].
pub const GRAPHICS_STATE_BYTES: usize = 82;

impl GraphicsState {
    /// Fixed little-endian layout for the pipeline recipe log (m6 p3g): eight 8-byte blend
    /// states (RT0, then RT1..7), ten state bytes, two 4-byte stencil faces.
    pub fn to_bytes(&self) -> [u8; GRAPHICS_STATE_BYTES] {
        let mut o = [0u8; GRAPHICS_STATE_BYTES];
        let blend = |b: &BlendState| [b.enable as u8, b.src, b.dst, b.op, b.src_alpha, b.dst_alpha, b.op_alpha, b.write_mask];
        o[..8].copy_from_slice(&blend(&self.blend));
        for (i, b) in self.mrt_blend.iter().enumerate() {
            o[8 + 8 * i..16 + 8 * i].copy_from_slice(&blend(b));
        }
        o[64..74].copy_from_slice(&[
            self.independent_blend as u8,
            self.cull_mode,
            self.front_counter_clockwise as u8,
            self.depth_enable as u8,
            self.depth_write as u8,
            self.depth_func,
            // Bit 1 = `depth_bias` (m6 p3lb), bit 2 = `depth_bounds` (m6 p3m12),
            // bits [4:3] = `polygon_mode` (0 FILL, 1 LINE, 2 POINT), bit 5 = `rasterizer_discard`
            // (m6 p3m16), bit 6 = `depth_before_shader` (m6 p3m19): zero for every state recorded
            // before they existed.
            self.depth_clip as u8
                | (self.depth_bias as u8) << 1
                | (self.depth_bounds as u8) << 2
                | ((self.polygon_mode & 3) << 3)
                | (self.rasterizer_discard as u8) << 5
                | (self.depth_before_shader as u8) << 6,
            self.stencil_enable as u8,
            self.stencil_read_mask,
            self.stencil_write_mask,
        ]);
        let face = |f: &StencilFace| [f.fail, f.depth_fail, f.pass, f.func];
        o[74..78].copy_from_slice(&face(&self.stencil_front));
        o[78..82].copy_from_slice(&face(&self.stencil_back));
        o
    }

    /// Inverse of [`Self::to_bytes`] (`None` for another length).
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != GRAPHICS_STATE_BYTES {
            return None;
        }
        let blend = |o: usize| BlendState {
            enable: b[o] != 0,
            src: b[o + 1],
            dst: b[o + 2],
            op: b[o + 3],
            src_alpha: b[o + 4],
            dst_alpha: b[o + 5],
            op_alpha: b[o + 6],
            write_mask: b[o + 7],
        };
        let face = |o: usize| StencilFace { fail: b[o], depth_fail: b[o + 1], pass: b[o + 2], func: b[o + 3] };
        Some(Self {
            blend: blend(0),
            mrt_blend: std::array::from_fn(|i| blend(8 + 8 * i)),
            independent_blend: b[64] != 0,
            cull_mode: b[65],
            front_counter_clockwise: b[66] != 0,
            depth_enable: b[67] != 0,
            depth_write: b[68] != 0,
            depth_func: b[69],
            depth_clip: b[70] & 1 != 0,
            depth_bias: b[70] & 2 != 0,
            depth_bounds: b[70] & 4 != 0,
            polygon_mode: (b[70] >> 3) & 3,
            rasterizer_discard: b[70] & 32 != 0,
            depth_before_shader: b[70] & 64 != 0,
            stencil_enable: b[71] != 0,
            stencil_read_mask: b[72],
            stencil_write_mask: b[73],
            stencil_front: face(74),
            stencil_back: face(78),
        })
    }

    /// Blend of colour attachment `i`.
    pub fn blend_for(&self, i: usize) -> BlendState {
        if self.independent_blend && (1..8).contains(&i) { self.mrt_blend[i - 1] } else { self.blend }
    }
}

fn vk_stencil_op(op: u8) -> vk::StencilOp {
    // D3D12_STENCIL_OP 1..8 = Vulkan 0..7 in the same order.
    vk::StencilOp::from_raw(op.clamp(1, 8) as i32 - 1)
}

fn vk_stencil_face(f: &StencilFace, read: u8, write: u8) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: vk_stencil_op(f.fail),
        pass_op: vk_stencil_op(f.pass),
        depth_fail_op: vk_stencil_op(f.depth_fail),
        compare_op: vk_compare_op(f.func),
        compare_mask: read as u32,
        write_mask: write as u32,
        reference: 0, // dynamic (`OMSetStencilRef`)
    }
}

/// `dualSrcBlend` was enabled on the device (set by [`crate::VkContext`] creation); without it
/// dual-source blend factors fall back to `OPAQUE`.
pub static DUAL_SRC_BLEND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a pipeline with `state` and fragment SPIR-V `fs` rendering into `colors` uses Vulkan
/// dual-source blending (`VK_BLEND_FACTOR_SRC1_*` on color attachment 0). Conservatively requires
/// `colors.len() == 1` (single non-integer, non-`UNDEFINED` attachment, matching
/// `maxFragmentDualSrcAttachments == 1`), `blend.enable`, `SRC1_*` factors, and a fragment module
/// that actually exports a second color output (`Location 1` or `(Location 0, Index 1)`).
pub fn dual_src_active(state: &GraphicsState, colors: &[vk::Format], fs: &[u32]) -> bool {
    let b = state.blend_for(0);
    DUAL_SRC_BLEND.load(std::sync::atomic::Ordering::Relaxed)
        && colors.len() == 1
        && colors[0] != vk::Format::UNDEFINED
        && int_class(colors[0]) == 0
        && b.enable
        && uses_dual_source(&b)
        && has_dual_source_output(fs)
}

/// Colour-blend attachment `i` of format `format` (`has_fs = false`: nothing is written).
fn attachment_blend(
    state: &GraphicsState,
    i: usize,
    format: vk::Format,
    has_fs: bool,
    allow_dual_src: bool,
) -> vk::PipelineColorBlendAttachmentState {
    let b = state.blend_for(i);
    // Dual-source factors need `dualSrcBlend` and a single active attachment (slot 0).
    let b = if uses_dual_source(&b) && !(allow_dual_src && i == 0) {
        BlendState { write_mask: b.write_mask, ..BlendState::OPAQUE }
    } else {
        b
    };
    let one = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(b.enable)
        .src_color_blend_factor(vk_blend_factor(b.src))
        .dst_color_blend_factor(vk_blend_factor(b.dst))
        .color_blend_op(vk_blend_op(b.op))
        .src_alpha_blend_factor(vk_blend_factor(b.src_alpha))
        .dst_alpha_blend_factor(vk_blend_factor(b.dst_alpha))
        .alpha_blend_op(vk_blend_op(b.op_alpha))
        .color_write_mask(vk::ColorComponentFlags::from_raw(b.write_mask as u32 & 0xF));
    if !has_fs || format == vk::Format::UNDEFINED {
        one.blend_enable(false).color_write_mask(vk::ColorComponentFlags::empty())
    } else if int_class(format) != 0 {
        // Integer formats cannot blend.
        one.blend_enable(false)
    } else {
        one
    }
}

/// Depth / stencil state of a pipeline rendering into `pass`.
fn depth_stencil_info(state: &GraphicsState, pass: &PassFormats) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let has_depth = pass.depth != vk::Format::UNDEFINED;
    let stencil = has_depth && has_stencil(pass.depth) && state.stencil_enable;
    vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(has_depth && state.depth_enable)
        .depth_write_enable(has_depth && state.depth_enable && state.depth_write)
        .depth_compare_op(vk_compare_op(state.depth_func))
        .stencil_test_enable(stencil)
        .front(vk_stencil_face(&state.stencil_front, state.stencil_read_mask, state.stencil_write_mask))
        .back(vk_stencil_face(&state.stencil_back, state.stencil_read_mask, state.stencil_write_mask))
        .depth_bounds_test_enable(has_depth && depth_bounds_on(state))
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0)
}

/// Vulkan 1.3 core Extended Dynamic State 1/2 active for compiled graphics/mesh pipelines
/// (set by [`crate::VkContext`] creation; disable with `HAMLET_EDS=0`).
pub static EDS_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether compiled graphics/mesh pipelines use Vulkan 1.3 Extended Dynamic State 1/2.
pub fn eds_enabled() -> bool {
    EDS_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Canonical topology-class representative for Vulkan 1.3 core `VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY`
/// (which allows switching dynamically within the same topology class: point, line, or triangle).
pub fn canonical_topology(t: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
    match t {
        vk::PrimitiveTopology::POINT_LIST => vk::PrimitiveTopology::POINT_LIST,
        vk::PrimitiveTopology::LINE_LIST
        | vk::PrimitiveTopology::LINE_STRIP
        | vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => vk::PrimitiveTopology::LINE_LIST,
        vk::PrimitiveTopology::PATCH_LIST => vk::PrimitiveTopology::PATCH_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// Return a copy of `state` with every EDS 1/2 dynamic field reset to a canonical default so
/// distinct D3D12 PSOs differing only in dynamic fixed-function state share one `VkPipeline`
/// and hit the exact same `VkPipelineCache` entry.
pub fn canonical_eds_state(state: &GraphicsState) -> GraphicsState {
    GraphicsState {
        cull_mode: 1,
        front_counter_clockwise: false,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        stencil_front: StencilFace::KEEP,
        stencil_back: StencilFace::KEEP,
        depth_bias: false,
        depth_bounds: false,
        rasterizer_discard: false,
        ..*state
    }
}

/// Emit all Vulkan 1.3 Extended Dynamic State 1/2 + core dynamic states for a compiled draw.
///
/// Pass `topology = Some(vk_topo)` for non-mesh, non-RECTLIST graphics pipelines (which declare
/// `VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY`), and `None` for mesh or RECTLIST pipelines.
///
/// # Safety
/// `cmd` must be in the recording state with a compiled EDS pipeline bound (or about to be drawn).
#[allow(clippy::too_many_arguments)]
pub unsafe fn apply_eds_state(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    state: &GraphicsState,
    pass_depth: vk::Format,
    topology: Option<vk::PrimitiveTopology>,
    depth_bias: [f32; 3],
    depth_bounds: [f32; 2],
) {
    let has_depth = pass_depth != vk::Format::UNDEFINED;
    let stencil_on = has_depth && has_stencil(pass_depth) && state.stencil_enable;
    let front = if state.front_counter_clockwise {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    let clamp = if depth_bias_clamp_available() { depth_bias[1] } else { 0.0 };
    unsafe {
        d.cmd_set_cull_mode(cmd, vk_cull_mode(state.cull_mode));
        d.cmd_set_front_face(cmd, front);
        d.cmd_set_rasterizer_discard_enable(cmd, state.rasterizer_discard);
        d.cmd_set_depth_bias_enable(cmd, state.depth_bias);
        d.cmd_set_depth_bias(cmd, depth_bias[0], clamp, depth_bias[2]);
        d.cmd_set_depth_test_enable(cmd, has_depth && state.depth_enable);
        d.cmd_set_depth_write_enable(cmd, has_depth && state.depth_enable && state.depth_write);
        d.cmd_set_depth_compare_op(cmd, vk_compare_op(state.depth_func));
        if DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed) {
            d.cmd_set_depth_bounds_test_enable(cmd, has_depth && state.depth_bounds);
            d.cmd_set_depth_bounds(cmd, depth_bounds[0], depth_bounds[1]);
        }
        d.cmd_set_stencil_test_enable(cmd, stencil_on);
        d.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, state.stencil_read_mask as u32);
        d.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, state.stencil_write_mask as u32);
        d.cmd_set_stencil_op(
            cmd,
            vk::StencilFaceFlags::FRONT,
            vk_stencil_op(state.stencil_front.fail),
            vk_stencil_op(state.stencil_front.pass),
            vk_stencil_op(state.stencil_front.depth_fail),
            vk_compare_op(state.stencil_front.func),
        );
        d.cmd_set_stencil_op(
            cmd,
            vk::StencilFaceFlags::BACK,
            vk_stencil_op(state.stencil_back.fail),
            vk_stencil_op(state.stencil_back.pass),
            vk_stencil_op(state.stencil_back.depth_fail),
            vk_compare_op(state.stencil_back.func),
        );
        if let Some(topo) = topology {
            d.cmd_set_primitive_topology(cmd, topo);
        }
    }
}

/// Dynamic states of every compiled graphics / mesh pipeline (legacy static path), then the
/// optional depth bias and depth bounds.
const DYNAMIC_STATES_ALL: [vk::DynamicState; 6] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_BOUNDS,
];
/// [`DYNAMIC_STATES_ALL`] without the depth bias.
const DYNAMIC_STATES_BOUNDS: [vk::DynamicState; 5] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BOUNDS,
];

/// Vulkan 1.3 EDS 1/2 dynamic states (with `DEPTH_BOUNDS` + `PRIMITIVE_TOPOLOGY`).
const EDS_STATES_FULL: [vk::DynamicState; 19] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
];
/// Vulkan 1.3 EDS 1/2 dynamic states without `DEPTH_BOUNDS` (with `PRIMITIVE_TOPOLOGY`).
const EDS_STATES_NO_BOUNDS_TOPO: [vk::DynamicState; 17] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
];

/// Dynamic states of a pipeline with `state`: the four common ones, `DEPTH_BIAS` with
/// [`GraphicsState::depth_bias`], `DEPTH_BOUNDS` with [`depth_bounds_on`].
pub fn dynamic_states(state: &GraphicsState) -> &'static [vk::DynamicState] {
    match (state.depth_bias, depth_bounds_on(state)) {
        (false, false) => &DYNAMIC_STATES_ALL[..4],
        (true, false) => &DYNAMIC_STATES_ALL[..5],
        (false, true) => &DYNAMIC_STATES_BOUNDS,
        (true, true) => &DYNAMIC_STATES_ALL,
    }
}

/// Dynamic states for a compiled pipeline, using Vulkan 1.3 EDS 1/2 when `use_eds` is true.
/// `allow_dynamic_topology` must be `false` for mesh pipelines and RECTLIST geometry pipelines.
pub fn dynamic_states_for(state: &GraphicsState, use_eds: bool, allow_dynamic_topology: bool) -> &'static [vk::DynamicState] {
    if !use_eds {
        return dynamic_states(state);
    }
    let bounds = DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed);
    match (bounds, allow_dynamic_topology) {
        (true, true) => &EDS_STATES_FULL,
        (true, false) => &EDS_STATES_FULL[..18],
        (false, true) => &EDS_STATES_NO_BOUNDS_TOPO,
        (false, false) => &EDS_STATES_FULL[..16],
    }
}

/// `depthBounds` was enabled on the device (set by [`crate::VkContext`] creation); without it
/// the test stays off and the bounds are never set.
pub static DEPTH_BOUNDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a pipeline with `state` runs the depth-bounds test (and declares its dynamic state).
pub fn depth_bounds_on(state: &GraphicsState) -> bool {
    state.depth_bounds && DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Depth bounds as Vulkan takes them: each in `0.0..=1.0`, a non-finite value replaced by the
/// end of the range it stands for (`VK_EXT_depth_range_unrestricted` is not enabled).
pub fn sanitize_depth_bounds(min: f32, max: f32) -> [f32; 2] {
    let lo = if min.is_finite() { min.clamp(0.0, 1.0) } else { 0.0 };
    let hi = if max.is_finite() { max.clamp(0.0, 1.0) } else { 1.0 };
    [lo, hi]
}

/// The title has asked for a non-zero depth bias at least once (`RSSetDepthBiasX`).
static DEPTH_BIAS_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Latch [`depth_bias_used`]; returns `true` on the first call.
pub fn note_depth_bias_used() -> bool {
    !DEPTH_BIAS_USED.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Whether pipelines with polygon offset enabled must carry a dynamic depth bias.
pub fn depth_bias_used() -> bool {
    DEPTH_BIAS_USED.load(std::sync::atomic::Ordering::Relaxed)
}

fn vk_blend_factor(b: u8) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match b {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        14 => F::CONSTANT_COLOR,
        15 => F::ONE_MINUS_CONSTANT_COLOR,
        16 => F::SRC1_COLOR,
        17 => F::ONE_MINUS_SRC1_COLOR,
        18 => F::SRC1_ALPHA,
        19 => F::ONE_MINUS_SRC1_ALPHA,
        20 => F::CONSTANT_ALPHA,
        21 => F::ONE_MINUS_CONSTANT_ALPHA,
        _ => F::ONE,
    }
}

fn vk_blend_op(op: u8) -> vk::BlendOp {
    match op {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// `D3D12_COMPARISON_FUNC` -> Vulkan.
pub fn vk_compare_op(f: u8) -> vk::CompareOp {
    match f {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

/// `depthClamp` was enabled on the device (set by [`crate::VkContext`] creation).
pub static DEPTH_CLAMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `depthBiasClamp` was enabled on the device; without it the clamp must stay 0.
pub static DEPTH_BIAS_CLAMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn depth_bias_clamp_available() -> bool {
    DEPTH_BIAS_CLAMP.load(std::sync::atomic::Ordering::Relaxed)
}

/// `fillModeNonSolid` was enabled on the device (set by [`crate::VkContext`] creation).
pub static FILL_MODE_NON_SOLID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `requiredSubgroupSizeStages` includes `FRAGMENT` with `[min, max]` containing 32
/// (set by [`crate::VkContext`] creation; disable at runtime with `HAMLET_PS_WAVE32=0`).
pub(crate) static FRAGMENT_SUBGROUP32: AtomicBool = AtomicBool::new(false);

fn fragment_wave32_available() -> bool {
    static ENV_ENABLED: OnceLock<bool> = OnceLock::new();
    FRAGMENT_SUBGROUP32.load(Ordering::Relaxed)
        && *ENV_ENABLED.get_or_init(|| {
            !std::env::var("HAMLET_PS_WAVE32").is_ok_and(|v| v.trim() == "0")
        })
}

fn depth_clamp_available() -> bool {
    DEPTH_CLAMP.load(std::sync::atomic::Ordering::Relaxed)
}

fn fill_mode_non_solid_available() -> bool {
    FILL_MODE_NON_SOLID.load(std::sync::atomic::Ordering::Relaxed)
}

fn vk_cull_mode(cull_mode: u8) -> vk::CullModeFlags {
    match cull_mode {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        4 => vk::CullModeFlags::FRONT_AND_BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

fn vk_polygon_mode(polygon_mode: u8) -> vk::PolygonMode {
    if !fill_mode_non_solid_available() {
        return vk::PolygonMode::FILL;
    }
    match polygon_mode {
        1 => vk::PolygonMode::LINE,
        2 => vk::PolygonMode::POINT,
        _ => vk::PolygonMode::FILL,
    }
}

/// True if `b` references any Vulkan dual-source blend factor (`SRC1_*`, D3D12 16..=19).
fn uses_dual_source(b: &BlendState) -> bool {
    [b.src, b.dst, b.src_alpha, b.dst_alpha].iter().any(|f| (16..=19).contains(f))
}

/// Attachment formats of the render pass a pipeline is used in.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PassFormats {
    pub colors: Vec<vk::Format>,
    /// `UNDEFINED` = no depth attachment.
    pub depth: vk::Format,
}

pub fn has_stencil(f: vk::Format) -> bool {
    matches!(f, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT)
}

fn create_shader_module(device: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    unsafe { device.create_shader_module(&info, None) }.context("vkCreateShaderModule failed")
}

/// First stage of a graphics program: a vertex shader or a `MeshEXT` shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FirstStage {
    Vertex,
    Mesh(MeshStage),
}

impl FirstStage {
    pub fn is_mesh(self) -> bool {
        matches!(self, Self::Mesh(_))
    }
}

/// A `MeshEXT` first stage, as the compiler lowered it. The caller fills it from the compiler,
/// so this crate holds no copy of the compiler's constants: `local_x` is the module's
/// work-group X size (`hamlet_ir::MESH_LOCAL_SIZE` for the NGG lowering) and `subgroup_size` is
/// its `requiredSubgroupSize` (`hamlet_spv::CompiledShader::subgroup_size`; 0 = don't care).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshStage {
    pub local_x: u32,
    pub subgroup_size: u32,
}

/// `stage` running with `requiredSubgroupSize = size` (chained through `info`; 0 = don't care,
/// nothing chained). Full subgroups are required whenever the work group's X size allows it
/// (`local_x % size == 0`); otherwise the last subgroup of a work group may be partial.
fn with_required_subgroup_size<'a>(
    stage: vk::PipelineShaderStageCreateInfo<'a>,
    local_x: u32,
    size: u32,
    info: &'a mut vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'a>,
) -> vk::PipelineShaderStageCreateInfo<'a> {
    if size == 0 {
        return stage;
    }
    *info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(size);
    let stage = if local_x % size == 0 { stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS) } else { stage };
    stage.push_next(info)
}

/// One compute pipeline from a `hamlet-spv` module (entry `main`, local size baked into the
/// SPIR-V) through `cache`, against `layout`. The stage runs with `required_subgroup_size`
/// (the compiled artifact's `subgroup_size`, so `s_*_b64 exec` code sees whole guest waves);
/// full subgroups are required whenever the work group's X size allows it
/// (`local_x % size == 0`).
pub(crate) fn create_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    local_x: u32,
    required_subgroup_size: u32,
) -> Result<vk::Pipeline> {
    let entry = c"main";
    let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(entry);
    let stage = with_required_subgroup_size(stage, local_x, required_subgroup_size, &mut subgroup);
    let mut ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    if crate::pipe_stats_active() {
        let mut fl = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        if crate::dump_isa_dir().is_some() {
            fl |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
        }
        ci = ci.flags(fl);
    }
    let info = [ci];
    let res = unsafe { device.create_compute_pipelines(cache, &info, None) };
    match res {
        Ok(p) => Ok(p[0]),
        Err((p, e)) => {
            for x in p {
                if x != vk::Pipeline::null() {
                    unsafe { device.destroy_pipeline(x, None) };
                }
            }
            Err(anyhow::anyhow!("vkCreateComputePipelines failed: {e}"))
        }
    }
}

/// Build one graphics pipeline for dynamic rendering with `pass` attachments, creating (and
/// destroying) its shader modules, without a pipeline cache. See [`create_graphics_pipeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    pass: &PassFormats,
    topology: vk::PrimitiveTopology,
    vs_words: &[u32],
    fs_words: &[u32],
    gs_words: Option<&[u32]>,
    state: &GraphicsState,
) -> Result<vk::Pipeline> {
    let mut modules = Vec::with_capacity(3);
    let destroy = |device: &ash::Device, m: &[vk::ShaderModule]| {
        for &x in m {
            unsafe { device.destroy_shader_module(x, None) };
        }
    };
    // Integer colour attachments take the exported dwords as integers (see
    // [`retype_integer_outputs`]). Vertex-only pipelines omit the fragment stage (`fs_words` empty).
    let has_fs = !fs_words.is_empty();
    let allow_dual_src = has_fs && dual_src_active(state, &pass.colors, fs_words);
    let retyped = if has_fs {
        prepare_fragment_module(fs_words, &pass.colors, state.depth_before_shader, allow_dual_src)
    } else {
        None
    };
    let fs_words = retyped.as_deref().unwrap_or(fs_words);
    let vm = create_shader_module(device, vs_words)?;
    modules.push(vm);
    let fm = if has_fs {
        match create_shader_module(device, fs_words) {
            Ok(m) => {
                modules.push(m);
                Some(m)
            }
            Err(e) => {
                destroy(device, &modules);
                return Err(e);
            }
        }
    } else {
        None
    };
    let gm = if let Some(gs) = gs_words {
        match create_shader_module(device, gs) {
            Ok(m) => {
                modules.push(m);
                Some(m)
            }
            Err(e) => {
                destroy(device, &modules);
                return Err(e);
            }
        }
    } else {
        None
    };
    let fs_wave32 = has_fs && !spirv_uses_subgroup_ops(fs_words);
    let res = create_graphics_pipeline(device, vk::PipelineCache::null(), layout, pass, topology, vm, fm, gm, state, allow_dual_src, false, fs_wave32);
    destroy(device, &modules);
    res
}

/// One graphics pipeline for dynamic rendering with `pass` attachments from existing modules,
/// through `cache`. Viewport, scissor and blend constants are dynamic (plus Vulkan 1.3 EDS 1/2
/// cull/front/depth/stencil/bias/bounds/discard/topology when `use_eds` is true). `fs` is optional
/// (vertex-only depth/stencil passes omit the fragment stage); `gs` is the optional geometry
/// stage (RECTLIST). When `fs_wave32` is true and the device supports required subgroup size 32
/// on `FRAGMENT`, the fragment stage requests Wave32. A fragment module bound to integer
/// attachments must already be retyped ([`retype_integer_outputs`]), and `allow_dual_src` must
/// match the `dual_src` flag passed to [`prepare_fragment_module`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_graphics_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    pass: &PassFormats,
    topology: vk::PrimitiveTopology,
    vs: vk::ShaderModule,
    fs: Option<vk::ShaderModule>,
    gs: Option<vk::ShaderModule>,
    state: &GraphicsState,
    allow_dual_src: bool,
    use_eds: bool,
    fs_wave32: bool,
) -> Result<vk::Pipeline> {
    let allow_dynamic_topology = use_eds && gs.is_none();
    let eff_state = if use_eds { canonical_eds_state(state) } else { *state };
    let eff_topology = if allow_dynamic_topology { canonical_topology(topology) } else { topology };
    let mut frag_subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stages = Vec::with_capacity(3);
    stages.push(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(ENTRY_MAIN),
    );
    if let Some(f) = fs {
        let mut frag_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(f)
            .name(ENTRY_MAIN);
        if fs_wave32 && fragment_wave32_available() {
            frag_stage = frag_stage.push_next(&mut frag_subgroup);
        }
        stages.push(frag_stage);
    }
    if let Some(g) = gs {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::GEOMETRY)
                .module(g)
                .name(ENTRY_MAIN),
        );
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(eff_topology);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let cull = vk_cull_mode(eff_state.cull_mode);
    // The compiled viewport has a negative height (D3D NDC +Y up maps 1:1), which keeps the
    // D3D winding: counter-clockwise in D3D screen space is counter-clockwise here.
    let front = if eff_state.front_counter_clockwise { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE };
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .rasterizer_discard_enable(eff_state.rasterizer_discard)
        .polygon_mode(vk_polygon_mode(eff_state.polygon_mode))
        .cull_mode(cull)
        .front_face(front)
        .depth_clamp_enable(!eff_state.depth_clip && depth_clamp_available())
        .depth_bias_enable(eff_state.depth_bias)
        .line_width(1.0);
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    // Without a fragment stage nothing is written to colour attachments.
    let blend_attachments: Vec<_> =
        pass.colors.iter().enumerate().map(|(i, &f)| attachment_blend(&eff_state, i, f, fs.is_some(), allow_dual_src)).collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let has_depth = pass.depth != vk::Format::UNDEFINED;
    let depth = depth_stencil_info(&eff_state, pass);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(dynamic_states_for(&eff_state, use_eds, allow_dynamic_topology));
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&pass.colors);
    if has_depth {
        rendering = rendering.depth_attachment_format(pass.depth);
        if has_stencil(pass.depth) {
            rendering = rendering.stencil_attachment_format(pass.depth);
        }
    }
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    if crate::pipe_stats_active() {
        let mut fl = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        if crate::dump_isa_dir().is_some() {
            fl |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
        }
        info = info.flags(fl);
    }
    if has_depth {
        info = info.depth_stencil_state(&depth);
    }
    let res = unsafe { device.create_graphics_pipelines(cache, &[info], None) };
    match res {
        Ok(p) => Ok(p[0]),
        Err((_, e)) => bail!("vkCreateGraphicsPipelines failed: {e}"),
    }
}

/// One mesh pipeline (`MeshEXT` + optional fragment) for dynamic rendering with `pass`
/// attachments: no vertex-input or input-assembly state, the mesh stage requests
/// `mesh.subgroup_size` (full subgroups whenever `mesh.local_x` allows it), optional
/// subgroup-independent fragment stages run Wave32 when
/// `fs_wave32` is true and supported, the rest as [`create_graphics_pipeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_mesh_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    pass: &PassFormats,
    ms: vk::ShaderModule,
    fs: Option<vk::ShaderModule>,
    state: &GraphicsState,
    allow_dual_src: bool,
    use_eds: bool,
    fs_wave32: bool,
    mesh: MeshStage,
) -> Result<vk::Pipeline> {
    let eff_state = if use_eds { canonical_eds_state(state) } else { *state };
    let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut frag_subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stages = Vec::with_capacity(2);
    let mesh_stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::MESH_EXT).module(ms).name(ENTRY_MAIN);
    stages.push(with_required_subgroup_size(mesh_stage, mesh.local_x, mesh.subgroup_size, &mut subgroup));
    if let Some(f) = fs {
        let mut frag_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(f)
            .name(ENTRY_MAIN);
        if fs_wave32 && fragment_wave32_available() {
            frag_stage = frag_stage.push_next(&mut frag_subgroup);
        }
        stages.push(frag_stage);
    }
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let cull = vk_cull_mode(eff_state.cull_mode);
    let front = if eff_state.front_counter_clockwise { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE };
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .rasterizer_discard_enable(eff_state.rasterizer_discard)
        .polygon_mode(vk_polygon_mode(eff_state.polygon_mode))
        .cull_mode(cull)
        .front_face(front)
        .depth_clamp_enable(!eff_state.depth_clip && depth_clamp_available())
        .depth_bias_enable(eff_state.depth_bias)
        .line_width(1.0);
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    // Without a fragment stage nothing is written to colour attachments.
    let blend_attachments: Vec<_> =
        pass.colors.iter().enumerate().map(|(i, &f)| attachment_blend(&eff_state, i, f, fs.is_some(), allow_dual_src)).collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let has_depth = pass.depth != vk::Format::UNDEFINED;
    let depth = depth_stencil_info(&eff_state, pass);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(dynamic_states_for(&eff_state, use_eds, false));
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&pass.colors);
    if has_depth {
        rendering = rendering.depth_attachment_format(pass.depth);
        if has_stencil(pass.depth) {
            rendering = rendering.stencil_attachment_format(pass.depth);
        }
    }
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    if crate::pipe_stats_active() {
        let mut fl = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        if crate::dump_isa_dir().is_some() {
            fl |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
        }
        info = info.flags(fl);
    }
    if has_depth {
        info = info.depth_stencil_state(&depth);
    }
    let res = unsafe { device.create_graphics_pipelines(cache, &[info], None) };
    match res {
        Ok(p) => Ok(p[0]),
        Err((_, e)) => bail!("vkCreateGraphicsPipelines (mesh) failed: {e}"),
    }
}

// ---------------------------------------------------------------------------------------------
// SPIR-V interface inspection
// ---------------------------------------------------------------------------------------------

const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_VARIABLE: u32 = 59;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_FLOAT: u32 = 22;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const OP_TYPE_INT: u32 = 21;
const OP_STORE: u32 = 62;
const OP_BITCAST: u32 = 124;
const OP_FUNCTION: u32 = 54;

/// Returns `true` if SPIR-V module `words` declares any subgroup-size-dependent capability or
/// decorates a variable/member with a subgroup-dependent `BuiltIn` (or is malformed).
///
/// Pure 2x2 quad capabilities (`GroupNonUniformQuad` = 68, `QuadControlKHR` = 5087, together with
/// their prerequisite `GroupNonUniform` = 61) are subgroup-size-independent on RDNA 3 (a quad is
/// always 4 lanes in both Wave32 and Wave64), so quad-mode fragment shaders without Ballot/Vote/
/// Shuffle/Arithmetic/Clustered capabilities or `SubgroupSize`/`SubgroupLocalInvocationId`
/// built-ins are safe to run Wave32. A bare `GroupNonUniform` (61) without any quad capability
/// (which could enable `OpGroupNonUniformElect`) is conservatively treated as subgroup-dependent.
///
/// Only scans the module header/declarations before the first `OpFunction` (O(header)).
pub(crate) fn spirv_uses_subgroup_ops(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return true;
    }
    let mut has_group_non_uniform = false;
    let mut has_quad_cap = false;
    let mut i = 5;
    while i < words.len() {
        let w = words[i];
        let opcode = w & 0xFFFF;
        let word_count = (w >> 16) as usize;
        if word_count == 0 || i + word_count > words.len() {
            return true;
        }
        if opcode == OP_FUNCTION {
            break;
        }
        if opcode == OP_CAPABILITY && word_count >= 2 {
            let cap = words[i + 1];
            if cap == 61 {
                has_group_non_uniform = true;
            } else if matches!(cap, 68 | 5087) {
                has_quad_cap = true;
            } else if matches!(
                cap,
                18         // Groups
                    | 62..=67 // GroupNonUniformVote .. GroupNonUniformClustered
                    | 4423 // SubgroupBallotKHR
                    | 4431 // SubgroupVoteKHR
                    | 5297 // GroupNonUniformPartitionedNV
                    | 5568 // SubgroupShuffleINTEL
                    | 6026 // GroupNonUniformRotateKHR
            ) {
                return true;
            }
        } else if opcode == OP_DECORATE
            && word_count >= 4
            && words[i + 2] == DEC_BUILTIN
            && matches!(words[i + 3], 36 | 38 | 40 | 41 | 4416..=4420)
        {
            return true;
        } else if opcode == OP_MEMBER_DECORATE
            && word_count >= 5
            && words[i + 3] == DEC_BUILTIN
            && matches!(words[i + 4], 36 | 38 | 40 | 41 | 4416..=4420)
        {
            return true;
        }
        i += word_count;
    }
    has_group_non_uniform && !has_quad_cap
}

/// Numeric class of a colour format: 0 float / normalized, 1 unsigned integer, 2 signed integer.
pub fn int_class(f: vk::Format) -> u8 {
    use vk::Format as F;
    match f {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT
        | F::R32G32B32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32 | F::A2R10G10B10_UINT_PACK32 | F::B8G8R8A8_UINT => 1,
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT
        | F::R32G32B32_SINT | F::R32G32B32A32_SINT | F::B8G8R8A8_SINT => 2,
        _ => 0,
    }
}

const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const SC_PRIVATE: u32 = 6;

/// The fragment module for a pass with `colors` attachments: outputs without an attachment
/// dropped ([`drop_unconsumed_outputs`]), then integer outputs retyped
/// ([`retype_integer_outputs`]). `None` when the module is used unchanged.
pub fn prepare_fragment_outputs(fs: &[u32], colors: &[vk::Format]) -> Option<Vec<u32>> {
    let dropped = drop_unconsumed_outputs_for_formats(fs, colors);
    let base = dropped.as_deref().unwrap_or(fs);
    retype_integer_outputs(base, colors).or(dropped)
}

/// Full fragment-module post-pass for a pipeline build: optional dual-source output remap
/// ([`remap_dual_source_output`]), [`prepare_fragment_outputs`], and when `force_early_z` is true
/// (`SetPixelShaderDepthForceZOrderX` or `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`),
/// [`inject_early_fragment_tests`]. `None` when the module is used unchanged.
pub fn prepare_fragment_module(fs: &[u32], colors: &[vk::Format], force_early_z: bool, dual_src: bool) -> Option<Vec<u32>> {
    let remapped = if dual_src { remap_dual_source_output(fs) } else { None };
    let base = remapped.as_deref().unwrap_or(fs);
    let retyped = prepare_fragment_outputs(base, colors).or(remapped);
    if !force_early_z {
        return retyped;
    }
    let base = retyped.as_deref().unwrap_or(fs);
    inject_early_fragment_tests(base).or(retyped)
}

/// True when fragment SPIR-V `fs` exports a second dual-source color output (either an
/// un-indexed `Output Location 1` ready for [`remap_dual_source_output`], or an existing
/// `Output` at `(Location 0, Index 1)`).
pub fn has_dual_source_output(fs: &[u32]) -> bool {
    use std::collections::HashMap;
    if fs.len() < 5 || fs[0] != 0x0723_0203 {
        return false;
    }
    let mut out_vars: Vec<u32> = Vec::new();
    let mut loc_of: HashMap<u32, u32> = HashMap::new();
    let mut idx_of: HashMap<u32, u32> = HashMap::new();
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if n == 0 || i + n > fs.len() {
            return false;
        }
        let a = &fs[i + 1..i + n];
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_LOCATION => {
                loc_of.insert(a[0], a[2]);
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_INDEX => {
                idx_of.insert(a[0], a[2]);
            }
            OP_VARIABLE if a.len() >= 3 && a[2] == SC_OUTPUT => {
                out_vars.push(a[1]);
            }
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    out_vars.iter().any(|v| {
        (loc_of.get(v) == Some(&1) && !idx_of.contains_key(v))
            || (loc_of.get(v) == Some(&0) && idx_of.get(v) == Some(&1))
    })
}

/// Remap a dual-source fragment shader's second colour export (`Output Location 1`, emitted from
/// RDNA `exp mrt1`) to `(Location 0, Index 1)`, and explicitly mark `Location 0` as `Index 0` so
/// Vulkan dual-source blend factors (`SRC1_COLOR` / `SRC1_ALPHA`) consume the second export on
/// attachment 0. `None` when the module has no `Output` variable at `Location 1` (or already has
/// an `Index` decoration on it).
pub fn remap_dual_source_output(fs: &[u32]) -> Option<Vec<u32>> {
    use std::collections::{HashMap, HashSet};
    if fs.len() < 5 || fs[0] != 0x0723_0203 {
        return None;
    }
    let mut out_vars: Vec<u32> = Vec::new();
    let mut loc_of: HashMap<u32, u32> = HashMap::new();
    let mut has_index: HashSet<u32> = HashSet::new();
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if n == 0 || i + n > fs.len() {
            return None;
        }
        let a = &fs[i + 1..i + n];
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_LOCATION => {
                loc_of.insert(a[0], a[2]);
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_INDEX => {
                has_index.insert(a[0]);
            }
            OP_VARIABLE if a.len() >= 3 && a[2] == SC_OUTPUT => {
                out_vars.push(a[1]);
            }
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    let src1 = out_vars
        .iter()
        .copied()
        .find(|v| loc_of.get(v) == Some(&1) && !has_index.contains(v))?;
    let src0 = out_vars
        .iter()
        .copied()
        .find(|v| loc_of.get(v) == Some(&0) && !has_index.contains(v));

    let mut out = Vec::with_capacity(fs.len() + 8);
    out.extend_from_slice(&fs[..5]);
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        let w = &fs[i..i + n];
        if op == OP_DECORATE && n == 4 && w[2] == DEC_LOCATION && w[1] == src1 && w[3] == 1 {
            out.extend_from_slice(&[(4 << 16) | OP_DECORATE, src1, DEC_LOCATION, 0]);
            out.extend_from_slice(&[(4 << 16) | OP_DECORATE, src1, DEC_INDEX, 1]);
        } else if op == OP_DECORATE && n == 4 && w[2] == DEC_LOCATION && Some(w[1]) == src0 && w[3] == 0 {
            out.extend_from_slice(w);
            out.extend_from_slice(&[(4 << 16) | OP_DECORATE, w[1], DEC_INDEX, 0]);
        } else {
            out.extend_from_slice(w);
        }
        i += n;
    }
    Some(out)
}

/// Inject `OpExecutionMode <entry_id> EarlyFragmentTests` into a fragment SPIR-V module
/// (`SetPixelShaderDepthForceZOrderX`, m6 p3m14a).
///
/// Returns `None` if the module is not valid SPIR-V, has no `Fragment` entry point, already
/// declares `EarlyFragmentTests`, or declares `DepthReplacing` / `StencilRefReplacingEXT`
/// (which cannot legally be combined with `EarlyFragmentTests` in Vulkan 1.4 SPIR-V).
pub fn inject_early_fragment_tests(fs: &[u32]) -> Option<Vec<u32>> {
    if fs.len() < 5 || fs[0] != 0x0723_0203 {
        return None;
    }
    let mut entry_id: Option<u32> = None;
    let mut insert_at: Option<usize> = None;
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if n == 0 || i + n > fs.len() {
            return None;
        }
        let a = &fs[i + 1..i + n];
        match op {
            OP_ENTRY_POINT if a.len() >= 2 && a[0] == EXEC_MODEL_FRAGMENT => {
                entry_id = Some(a[1]);
                insert_at = Some(i + n);
            }
            OP_EXECUTION_MODE if a.len() >= 2 => {
                if Some(a[0]) == entry_id {
                    if matches!(
                        a[1],
                        EXEC_MODE_EARLY_FRAGMENT_TESTS | EXEC_MODE_DEPTH_REPLACING | EXEC_MODE_STENCIL_REF_REPLACING_EXT
                    ) {
                        return None;
                    }
                }
                insert_at = Some(i + n);
            }
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    let (entry_id, at) = (entry_id?, insert_at?);
    let mut out = Vec::with_capacity(fs.len() + 3);
    out.extend_from_slice(&fs[..at]);
    out.extend_from_slice(&[(3 << 16) | OP_EXECUTION_MODE, entry_id, EXEC_MODE_EARLY_FRAGMENT_TESTS]);
    out.extend_from_slice(&fs[at..]);
    Some(out)
}

/// Colour outputs at `Location >= color_count` turned into `Private` variables (their
/// `Location` decorations removed), so a pass with fewer colour attachments than the program
/// exports does not write an output that no `VkRenderingInfo::pColorAttachments[n]` consumes
/// (VVL `Undefined-Value-ShaderOutputNotConsumed-DynamicRendering`). The stores stay and
/// become dead writes to a private variable; built-ins (`FragDepth`) carry no `Location` and are
/// kept. `None` when no output needs it.
pub fn drop_unconsumed_outputs(fs: &[u32], color_count: usize) -> Option<Vec<u32>> {
    let dummy = vec![vk::Format::R8G8B8A8_UNORM; color_count];
    drop_unconsumed_outputs_for_formats(fs, &dummy)
}

/// Demote fragment `Output` variables targeting either `Location >= colors.len()` or an
/// interior unused (`vk::Format::UNDEFINED`) color attachment slot to `Private`, keeping
/// dynamic-rendering pipelines free of `ShaderOutputNotConsumed` VVL warnings.
pub fn drop_unconsumed_outputs_for_formats(fs: &[u32], colors: &[vk::Format]) -> Option<Vec<u32>> {
    use std::collections::{HashMap, HashSet};
    if fs.len() < 5 || fs[0] != 0x0723_0203 {
        return None;
    }
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut out_vars: Vec<(u32, u32)> = Vec::new(); // (var id, pointer type)
    let mut out_ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut private_ptr: HashMap<u32, u32> = HashMap::new(); // pointee -> Private pointer
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if n == 0 || i + n > fs.len() {
            return None;
        }
        let a = &fs[i + 1..i + n];
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_LOCATION => {
                location.insert(a[0], a[2]);
            }
            OP_TYPE_POINTER if a.len() >= 3 && a[1] == SC_OUTPUT => {
                out_ptr_pointee.insert(a[0], a[2]);
            }
            OP_TYPE_POINTER if a.len() >= 3 && a[1] == SC_PRIVATE => {
                private_ptr.entry(a[2]).or_insert(a[0]);
            }
            OP_VARIABLE if a.len() >= 3 && a[2] == SC_OUTPUT => out_vars.push((a[1], a[0])),
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    let targets: HashSet<u32> = out_vars
        .iter()
        .filter(|(var, _)| {
            location
                .get(var)
                .is_some_and(|&l| colors.get(l as usize).is_none_or(|&f| f == vk::Format::UNDEFINED))
        })
        .map(|&(var, _)| var)
        .collect();
    if targets.is_empty() {
        return None;
    }
    // Before SPIR-V 1.4 the entry-point interface lists only Input / Output variables.
    let strip_interface = fs[1] < 0x0001_0400;
    let mut bound = fs[3];
    let mut out = Vec::with_capacity(fs.len() + 8);
    out.extend_from_slice(&fs[..5]);
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        let w = &fs[i..i + n];
        match op {
            OP_DECORATE if n >= 3 && targets.contains(&w[1]) => {}
            OP_ENTRY_POINT if strip_interface => {
                // [op, model, id, name..., interface...]: the name is a nul-terminated string.
                let name_words = w[3..].iter().position(|x| x.to_le_bytes().contains(&0)).map_or(n - 3, |p| p + 1);
                let head = 3 + name_words;
                let mut e: Vec<u32> = w[..head.min(n)].to_vec();
                e.extend(w[head.min(n)..].iter().copied().filter(|id| !targets.contains(id)));
                e[0] = ((e.len() as u32) << 16) | OP_ENTRY_POINT;
                out.extend(e);
            }
            OP_VARIABLE if n >= 4 && w[3] == SC_OUTPUT && targets.contains(&w[2]) => {
                let pointee = out_ptr_pointee.get(&w[1]).copied()?;
                let ptr = match private_ptr.get(&pointee) {
                    Some(&p) => p,
                    None => {
                        let p = bound;
                        bound += 1;
                        out.extend([(4 << 16) | OP_TYPE_POINTER, p, SC_PRIVATE, pointee]);
                        private_ptr.insert(pointee, p);
                        p
                    }
                };
                let mut v = w.to_vec();
                v[1] = ptr;
                v[3] = SC_PRIVATE;
                out.extend(v);
            }
            _ => out.extend_from_slice(w),
        }
        i += n;
    }
    out[3] = bound;
    Some(out)
}

/// Fragment outputs bound to integer attachments, retyped. `hamlet-spv` declares every colour
/// output as `vec4<f32>` holding the raw dwords the `exp` instruction wrote; the hardware writes
/// those dwords unchanged to a `UINT` / `SINT` target. Here each such output becomes a
/// `vec4<u32>` / `vec4<i32>` variable and every store to it stores the bit-cast vector, so the
/// attachment receives the same bits (and the shader output type matches the attachment's
/// numeric type, as Vulkan requires). `None` when no output needs it.
pub fn retype_integer_outputs(fs: &[u32], colors: &[vk::Format]) -> Option<Vec<u32>> {
    use std::collections::HashMap;
    if fs.len() < 5 || fs[0] != 0x0723_0203 || colors.iter().all(|&f| int_class(f) == 0) {
        return None;
    }
    // Pass 1: locations, output variables, existing types.
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut out_vars: Vec<(u32, usize)> = Vec::new(); // (var id, word index of the OpVariable)
    let mut int_types: HashMap<u32, u32> = HashMap::new(); // signedness -> id
    let mut vec4_of: HashMap<u32, u32> = HashMap::new(); // component type -> vec4 id
    let mut out_ptr_to: HashMap<u32, u32> = HashMap::new(); // pointee -> Output pointer id
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if n == 0 || i + n > fs.len() {
            return None;
        }
        let a = &fs[i + 1..i + n];
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_LOCATION => {
                location.insert(a[0], a[2]);
            }
            OP_TYPE_INT if a.len() >= 3 && a[1] == 32 => {
                int_types.entry(a[2]).or_insert(a[0]);
            }
            OP_TYPE_VECTOR if a.len() >= 3 && a[2] == 4 => {
                vec4_of.entry(a[1]).or_insert(a[0]);
            }
            OP_TYPE_POINTER if a.len() >= 3 && a[1] == SC_OUTPUT => {
                out_ptr_to.entry(a[2]).or_insert(a[0]);
            }
            OP_VARIABLE if a.len() >= 3 => {
                if a[2] == SC_OUTPUT {
                    out_vars.push((a[1], i));
                }
            }
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    let targets: Vec<(u32, usize, u8)> = out_vars
        .iter()
        .filter_map(|&(var, at)| {
            let loc = *location.get(&var)?;
            let class = int_class(*colors.get(loc as usize)?);
            (class != 0).then_some((var, at, class))
        })
        .collect();
    if targets.is_empty() {
        return None;
    }
    let mut bound = fs[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };
    // New type declarations, emitted with the retyped variables just before the first
    // function (after every existing global, so any existing type they use is declared).
    let mut decls: Vec<u32> = Vec::new();
    let mut class_types: HashMap<u8, (u32, u32)> = HashMap::new(); // class -> (vec4, Output ptr)
    for &(_, _, class) in &targets {
        if class_types.contains_key(&class) {
            continue;
        }
        let signed = (class == 2) as u32;
        let int = match int_types.get(&signed) {
            Some(&t) => t,
            None => {
                let t = fresh();
                decls.extend([(4 << 16) | OP_TYPE_INT, t, 32, signed]);
                int_types.insert(signed, t);
                t
            }
        };
        let vec4 = match vec4_of.get(&int) {
            Some(&t) => t,
            None => {
                let t = fresh();
                decls.extend([(4 << 16) | OP_TYPE_VECTOR, t, int, 4]);
                vec4_of.insert(int, t);
                t
            }
        };
        let ptr = match out_ptr_to.get(&vec4) {
            Some(&t) => t,
            None => {
                let t = fresh();
                decls.extend([(4 << 16) | OP_TYPE_POINTER, t, SC_OUTPUT, vec4]);
                out_ptr_to.insert(vec4, t);
                t
            }
        };
        class_types.insert(class, (vec4, ptr));
    }
    let var_class: HashMap<u32, u8> = targets.iter().map(|&(v, _, c)| (v, c)).collect();
    let var_at: HashMap<usize, u8> = targets.iter().map(|&(_, at, c)| (at, c)).collect();
    // Pass 2: rewrite.
    let mut moved: Vec<u32> = Vec::new();
    let mut flushed = false;
    let mut out = Vec::with_capacity(fs.len() + decls.len() + 8 * targets.len());
    out.extend_from_slice(&fs[..5]);
    let mut i = 5;
    while i < fs.len() {
        let n = (fs[i] >> 16) as usize;
        let op = fs[i] & 0xFFFF;
        if op == OP_FUNCTION && !flushed {
            out.append(&mut decls);
            out.append(&mut moved);
            flushed = true;
        }
        if let Some(class) = var_at.get(&i) {
            // OpVariable [result type, result, storage class, ...]: new pointer type, moved
            // after the new declarations.
            let mut w = fs[i..i + n].to_vec();
            w[1] = class_types[class].1;
            moved.extend(w);
        } else if op == OP_STORE && n >= 3 && var_class.contains_key(&fs[i + 1]) {
            let (vec4, _) = class_types[&var_class[&fs[i + 1]]];
            let cast = fresh();
            out.extend([(4 << 16) | OP_BITCAST, vec4, cast, fs[i + 2]]);
            let mut w = fs[i..i + n].to_vec();
            w[2] = cast;
            out.extend(w);
        } else {
            out.extend_from_slice(&fs[i..i + n]);
        }
        i += n;
    }
    if !flushed {
        return None;
    }
    out[3] = bound;
    Some(out)
}

/// One user-location interface variable: `(location, decorated Flat)`.
pub type InterfaceSlot = (u32, bool);

/// `Location`-decorated variables of `storage_class` in a SPIR-V module, sorted by location.
/// Fails unless every one is a 4 x f32 vector (the only shape `hamlet-spv` emits).
pub fn interface_locations(words: &[u32], storage_class: u32) -> Result<Vec<InterfaceSlot>> {
    use std::collections::HashMap;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        bail!("not a SPIR-V module");
    }
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut flat: HashMap<u32, bool> = HashMap::new();
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut vec4f: HashMap<u32, bool> = HashMap::new();
    let mut f32_types: Vec<u32> = Vec::new();
    let mut vars: Vec<(u32, u32)> = Vec::new(); // (var id, pointer type)
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if n == 0 || i + n > words.len() {
            bail!("malformed SPIR-V at word {i}");
        }
        let a = &words[i + 1..i + n];
        match op {
            OP_DECORATE if a.len() >= 2 => match a[1] {
                DEC_LOCATION if a.len() >= 3 => {
                    location.insert(a[0], a[2]);
                }
                DEC_FLAT => {
                    flat.insert(a[0], true);
                }
                _ => {}
            },
            OP_TYPE_FLOAT if a.len() >= 2 && a[1] == 32 => f32_types.push(a[0]),
            OP_TYPE_VECTOR if a.len() >= 3 => {
                vec4f.insert(a[0], a[2] == 4 && f32_types.contains(&a[1]));
            }
            OP_TYPE_POINTER if a.len() >= 3 && a[1] == storage_class => {
                ptr_pointee.insert(a[0], a[2]);
            }
            OP_VARIABLE if a.len() >= 3 && a[2] == storage_class => vars.push((a[1], a[0])),
            _ => {}
        }
        i += n;
    }
    let mut out = Vec::new();
    for (var, ptr) in vars {
        let Some(&loc) = location.get(&var) else { continue };
        let pointee = ptr_pointee.get(&ptr).copied().unwrap_or(0);
        if !vec4f.get(&pointee).copied().unwrap_or(false) {
            bail!("interface variable at location {loc} is not a vec4 of f32");
        }
        out.push((loc, flat.get(&var).copied().unwrap_or(false)));
    }
    out.sort_unstable();
    Ok(out)
}

/// Vertex-stage outputs (`Output Location n`).
pub fn vertex_output_locations(vs: &[u32]) -> Result<Vec<InterfaceSlot>> {
    interface_locations(vs, SC_OUTPUT)
}

/// Fragment-stage inputs (`Input Location n`).
pub fn fragment_input_locations(fs: &[u32]) -> Result<Vec<InterfaceSlot>> {
    interface_locations(fs, SC_INPUT)
}

// ---------------------------------------------------------------------------------------------
// RECTLIST geometry shader
// ---------------------------------------------------------------------------------------------

/// Geometry shader (SPIR-V 1.6) expanding each input triangle `v0, v1, v2` into the strip
/// `r, a, b, v3` with `r` the right-angle corner and `v3 = a + b - r` (module docs), for
/// `BuiltIn Position` and one `vec4` per
/// entry of `slots` (`(location, flat)`; a flat slot's output is decorated `Flat` so it
/// matches a flat fragment input).
pub fn rect_list_geometry_shader(slots: &[InterfaceSlot]) -> Vec<u32> {
    const OP_CAPABILITY: u16 = 17;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_DECORATE: u16 = 71;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_ARRAY: u16 = 28;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_F_ADD: u16 = 129;
    const OP_F_SUB: u16 = 131;
    const OP_F_MUL: u16 = 133;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const OP_LOGICAL_AND: u16 = 167;
    const OP_LOGICAL_NOT: u16 = 168;
    const OP_SELECT: u16 = 169;
    const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
    const OP_EMIT_VERTEX: u16 = 218;
    const OP_END_PRIMITIVE: u16 = 219;
    const OP_LABEL: u16 = 248;
    const OP_RETURN: u16 = 253;
    const CAP_GEOMETRY: u32 = 2;
    const MODEL_GEOMETRY: u32 = 3;
    const MODE_INVOCATIONS: u32 = 0;
    const MODE_TRIANGLES: u32 = 22;
    const MODE_OUTPUT_VERTICES: u32 = 26;
    const MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
    const DEC_BUILTIN: u32 = 11;
    const DEC_FLAT_: u32 = 14;
    const DEC_LOCATION_: u32 = 30;
    const BUILTIN_POSITION: u32 = 0;
    const SC_INPUT_: u32 = 1;
    const SC_OUTPUT_: u32 = 3;

    let mut m = Module::new();
    let main = m.id();
    let t_void = m.id();
    let t_fn = m.id();
    let t_f32 = m.id();
    let t_u32 = m.id();
    let t_v4 = m.id();
    let t_bool = m.id();
    let c = [m.id(), m.id(), m.id()];
    let c3 = m.id();
    let t_arr = m.id();
    let p_in_arr = m.id();
    let p_in_v4 = m.id();
    let p_out_v4 = m.id();

    // Variable pairs: position first, then the user locations.
    let n = slots.len() + 1;
    let ins: Vec<u32> = (0..n).map(|_| m.id()).collect();
    let outs: Vec<u32> = (0..n).map(|_| m.id()).collect();
    let mut interface = ins.clone();
    interface.extend_from_slice(&outs);

    m.pre(OP_CAPABILITY, &[CAP_GEOMETRY]);
    m.pre(OP_MEMORY_MODEL, &[0, 1]);
    m.entry_point(MODEL_GEOMETRY, main, &interface);
    m.pre(OP_EXECUTION_MODE, &[main, MODE_TRIANGLES]);
    m.pre(OP_EXECUTION_MODE, &[main, MODE_INVOCATIONS, 1]);
    m.pre(OP_EXECUTION_MODE, &[main, MODE_OUTPUT_TRIANGLE_STRIP]);
    m.pre(OP_EXECUTION_MODE, &[main, MODE_OUTPUT_VERTICES, 4]);

    m.ann(OP_DECORATE, &[ins[0], DEC_BUILTIN, BUILTIN_POSITION]);
    m.ann(OP_DECORATE, &[outs[0], DEC_BUILTIN, BUILTIN_POSITION]);
    for (k, &(loc, flat)) in slots.iter().enumerate() {
        m.ann(OP_DECORATE, &[ins[k + 1], DEC_LOCATION_, loc]);
        m.ann(OP_DECORATE, &[outs[k + 1], DEC_LOCATION_, loc]);
        if flat {
            m.ann(OP_DECORATE, &[ins[k + 1], DEC_FLAT_]);
            m.ann(OP_DECORATE, &[outs[k + 1], DEC_FLAT_]);
        }
    }

    m.global(OP_TYPE_VOID, &[t_void]);
    m.global(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    m.global(OP_TYPE_FLOAT, &[t_f32, 32]);
    m.global(OP_TYPE_INT, &[t_u32, 32, 0]);
    m.global(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    m.global(OP_TYPE_BOOL, &[t_bool]);
    for (i, id) in c.iter().enumerate() {
        m.global(OP_CONSTANT, &[t_u32, *id, i as u32]);
    }
    m.global(OP_CONSTANT, &[t_u32, c3, 3]);
    m.global(OP_TYPE_ARRAY, &[t_arr, t_v4, c3]);
    m.global(OP_TYPE_POINTER, &[p_in_arr, SC_INPUT_, t_arr]);
    m.global(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT_, t_v4]);
    m.global(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT_, t_v4]);
    for k in 0..n {
        m.global(OP_VARIABLE, &[p_in_arr, ins[k], SC_INPUT_]);
        m.global(OP_VARIABLE, &[p_out_v4, outs[k], SC_OUTPUT_]);
    }

    let label = m.id();
    m.code(OP_FUNCTION, &[t_void, main, 0, t_fn]);
    m.code(OP_LABEL, &[label]);
    // vals[k] = [v0, v1, v2, v3] of variable k.
    let mut vals: Vec<[u32; 4]> = Vec::with_capacity(n);
    for &var in &ins {
        let mut v = [0u32; 4];
        for (i, ci) in c.iter().enumerate() {
            let p = m.id();
            m.code(OP_ACCESS_CHAIN, &[p_in_v4, p, var, *ci]);
            let x = m.id();
            m.code(OP_LOAD, &[t_v4, x, p]);
            v[i] = x;
        }
        vals.push(v);
    }
    // m6 p3i: the right-angle corner `r` is the vertex whose two edges have the smallest
    // squared dot product in clip x/y (ties prefer v1, then v0). The strip is `r, a, b, v3`
    // with `(a, b)` the next two vertices in input order and `v3 = a + b - r`.
    let pos = vals[0];
    let mut xy = [[0u32; 2]; 3];
    for (i, p) in pos.iter().take(3).enumerate() {
        for (j, comp) in xy[i].iter_mut().enumerate() {
            *comp = m.id();
            m.code(OP_COMPOSITE_EXTRACT, &[t_f32, *comp, *p, j as u32]);
        }
    }
    let mut sq = [0u32; 3];
    for i in 0..3 {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let mut terms = [0u32; 2];
        for (j, term) in terms.iter_mut().enumerate() {
            let ea = m.id();
            m.code(OP_F_SUB, &[t_f32, ea, xy[a][j], xy[i][j]]);
            let eb = m.id();
            m.code(OP_F_SUB, &[t_f32, eb, xy[b][j], xy[i][j]]);
            *term = m.id();
            m.code(OP_F_MUL, &[t_f32, *term, ea, eb]);
        }
        let dot = m.id();
        m.code(OP_F_ADD, &[t_f32, dot, terms[0], terms[1]]);
        sq[i] = m.id();
        m.code(OP_F_MUL, &[t_f32, sq[i], dot, dot]);
    }
    let le = |m: &mut Module, x: u32, y: u32| {
        let r = m.id();
        m.code(OP_F_ORD_LESS_THAN_EQUAL, &[t_bool, r, x, y]);
        r
    };
    let and = |m: &mut Module, x: u32, y: u32| {
        let r = m.id();
        m.code(OP_LOGICAL_AND, &[t_bool, r, x, y]);
        r
    };
    let (l10, l12, l02) = (le(&mut m, sq[1], sq[0]), le(&mut m, sq[1], sq[2]), le(&mut m, sq[0], sq[2]));
    let is1 = and(&mut m, l10, l12);
    let not1 = m.id();
    m.code(OP_LOGICAL_NOT, &[t_bool, not1, is1]);
    let is0 = and(&mut m, not1, l02);
    for v in vals.iter_mut() {
        let sel = |m: &mut Module, r0: u32, r1: u32, r2: u32| {
            let inner = m.id();
            m.code(OP_SELECT, &[t_v4, inner, is1, r1, r2]);
            let outer = m.id();
            m.code(OP_SELECT, &[t_v4, outer, is0, r0, inner]);
            outer
        };
        let r = sel(&mut m, v[0], v[1], v[2]);
        let a = sel(&mut m, v[1], v[2], v[0]);
        let b = sel(&mut m, v[2], v[0], v[1]);
        let ab = m.id();
        m.code(OP_F_ADD, &[t_v4, ab, a, b]);
        let v3 = m.id();
        m.code(OP_F_SUB, &[t_v4, v3, ab, r]);
        *v = [r, a, b, v3];
    }
    for corner in 0..4 {
        for (k, &out) in outs.iter().enumerate() {
            m.code(OP_STORE, &[out, vals[k][corner]]);
        }
        m.code(OP_EMIT_VERTEX, &[]);
    }
    m.code(OP_END_PRIMITIVE, &[]);
    m.code(OP_RETURN, &[]);
    m.code(OP_FUNCTION_END, &[]);
    m.finish()
}

/// CPU reference of the expansion: the strip [`rect_list_geometry_shader`] emits for one
/// rectangle's three vertices.
pub fn rect_list_strip(v: [[f32; 4]; 3]) -> [[f32; 4]; 4] {
    let sq = |i: usize| {
        let (a, b) = (v[(i + 1) % 3], v[(i + 2) % 3]);
        let d = (a[0] - v[i][0]) * (b[0] - v[i][0]) + (a[1] - v[i][1]) * (b[1] - v[i][1]);
        d * d
    };
    let (s0, s1, s2) = (sq(0), sq(1), sq(2));
    let r = if s1 <= s0 && s1 <= s2 {
        1
    } else if s0 <= s2 {
        0
    } else {
        2
    };
    let (a, b) = (v[(r + 1) % 3], v[(r + 2) % 3]);
    let v3 = std::array::from_fn(|i| a[i] + b[i] - v[r][i]);
    [v[r], a, b, v3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undefined_color_slot_disables_blend_and_write_mask() {
        let state = GraphicsState::default();
        let unused = attachment_blend(&state, 0, vk::Format::UNDEFINED, true, false);
        assert_eq!(unused.blend_enable, vk::FALSE);
        assert!(unused.color_write_mask.is_empty());

        let active = attachment_blend(&state, 1, vk::Format::R8G8B8A8_UNORM, true, false);
        assert_eq!(active.blend_enable, vk::TRUE);
        assert_eq!(active.color_write_mask, vk::ColorComponentFlags::RGBA);
    }

    fn make_test_fs(locations: &[u32], depth_replacing: bool) -> Vec<u32> {
        let mut fs: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 12 + locations.len() as u32, 0];
        let mut push = |op: u32, args: &[u32]| {
            fs.push((((args.len() + 1) as u32) << 16) | op);
            fs.extend_from_slice(args);
        };
        let (f_main, t_void, t_fn, t_f32, t_v4, t_pout, c_zero, c_v0, lbl) = (1, 2, 3, 4, 5, 6, 7, 8, 9);
        let vars: Vec<u32> = (0..locations.len()).map(|i| 10 + i as u32).collect();
        push(17, &[1]); // OpCapability Shader
        push(14, &[0, 1]); // OpMemoryModel Logical GLSL450
        let mut ep = vec![EXEC_MODEL_FRAGMENT, f_main, u32::from_le_bytes(*b"main"), 0];
        ep.extend_from_slice(&vars);
        push(OP_ENTRY_POINT, &ep);
        push(OP_EXECUTION_MODE, &[f_main, 7]); // OriginUpperLeft
        if depth_replacing {
            push(OP_EXECUTION_MODE, &[f_main, EXEC_MODE_DEPTH_REPLACING]);
        }
        for (&v, &loc) in vars.iter().zip(locations.iter()) {
            push(OP_DECORATE, &[v, DEC_LOCATION, loc]);
        }
        push(19, &[t_void]);
        push(33, &[t_fn, t_void]);
        push(OP_TYPE_FLOAT, &[t_f32, 32]);
        push(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
        push(OP_TYPE_POINTER, &[t_pout, SC_OUTPUT, t_v4]);
        push(43, &[t_f32, c_zero, 0]);
        push(44, &[t_v4, c_v0, c_zero, c_zero, c_zero, c_zero]);
        for &v in &vars {
            push(OP_VARIABLE, &[t_pout, v, SC_OUTPUT]);
        }
        push(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        push(248, &[lbl]);
        for &v in &vars {
            push(OP_STORE, &[v, c_v0]);
        }
        push(253, &[]);
        push(56, &[]);
        fs
    }

    #[test]
    fn dual_source_blend_preserved_for_single_color_and_stripped_for_mrt() {
        let dual = BlendState { enable: true, src: 2, dst: 16, op: 1, src_alpha: 2, dst_alpha: 18, op_alpha: 1, write_mask: 0xF };
        let state = GraphicsState { blend: dual, ..Default::default() };

        let allowed = attachment_blend(&state, 0, vk::Format::R16G16B16A16_SFLOAT, true, true);
        assert_eq!(allowed.blend_enable, vk::TRUE);
        assert_eq!(allowed.src_color_blend_factor, vk::BlendFactor::ONE);
        assert_eq!(allowed.dst_color_blend_factor, vk::BlendFactor::SRC1_COLOR);
        assert_eq!(allowed.dst_alpha_blend_factor, vk::BlendFactor::SRC1_ALPHA);

        let stripped_slot0 = attachment_blend(&state, 0, vk::Format::R16G16B16A16_SFLOAT, true, false);
        assert_eq!(stripped_slot0.blend_enable, vk::FALSE);
        assert_eq!(stripped_slot0.color_write_mask, vk::ColorComponentFlags::RGBA);

        let stripped_slot1 = attachment_blend(&state, 1, vk::Format::R16G16B16A16_SFLOAT, true, true);
        assert_eq!(stripped_slot1.blend_enable, vk::FALSE);

        // Exercise `dual_src_active` across feature flag, MRT count, format class, blend.enable, and shader outputs.
        let fs_dual = make_test_fs(&[0, 1], false);
        let fs_single = make_test_fs(&[0], false);
        let prev = DUAL_SRC_BLEND.swap(false, std::sync::atomic::Ordering::Relaxed);
        assert!(!dual_src_active(&state, &[vk::Format::R16G16B16A16_SFLOAT], &fs_dual));
        DUAL_SRC_BLEND.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(dual_src_active(&state, &[vk::Format::R16G16B16A16_SFLOAT], &fs_dual));
        assert!(!dual_src_active(&state, &[vk::Format::R16G16B16A16_SFLOAT, vk::Format::R8G8B8A8_UNORM], &fs_dual));
        assert!(!dual_src_active(&state, &[vk::Format::UNDEFINED], &fs_dual));
        assert!(!dual_src_active(&state, &[vk::Format::R32G32B32A32_UINT], &fs_dual));
        assert!(!dual_src_active(&state, &[vk::Format::R16G16B16A16_SFLOAT], &fs_single));
        let disabled = GraphicsState { blend: BlendState { enable: false, ..dual }, ..Default::default() };
        assert!(!dual_src_active(&disabled, &[vk::Format::R16G16B16A16_SFLOAT], &fs_dual));
        DUAL_SRC_BLEND.store(prev, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn depth_before_shader_round_trips_and_omits_default_from_debug() {
        let def = GraphicsState::default();
        let b_def = def.to_bytes();
        assert_eq!(b_def[70] & 64, 0);
        assert!(!format!("{def:?}").contains("depth_before_shader"));
        assert_eq!(GraphicsState::from_bytes(&b_def), Some(def));

        let on = GraphicsState { depth_before_shader: true, ..def };
        let b_on = on.to_bytes();
        assert_ne!(b_on[70] & 64, 0);
        assert!(format!("{on:?}").contains("depth_before_shader: true"));
        assert_eq!(GraphicsState::from_bytes(&b_on), Some(on));

        // DepthReplacing modules must not get EarlyFragmentTests injected.
        let fs_z = make_test_fs(&[0], true);
        assert_eq!(prepare_fragment_module(&fs_z, &[vk::Format::R8G8B8A8_UNORM], true, false), None);
    }

    #[test]
    fn remap_dual_source_output_rewrites_location1_to_location0_index1() {
        let fs = make_test_fs(&[0, 1, 2], false);
        let (v_out0, v_out1, v_out2) = (10u32, 11u32, 12u32);

        // Missing Location 1 returns None.
        assert_eq!(remap_dual_source_output(&make_test_fs(&[0], false)), None);
        // Location 1 without Location 0 still remaps cleanly.
        assert!(remap_dual_source_output(&make_test_fs(&[1], false)).is_some());

        // With dual_src=true and 1 color attachment: Location 1 -> (Location 0, Index 1),
        // Location 2 is demoted to Private, and EarlyFragmentTests is injected.
        let patched = prepare_fragment_module(&fs, &[vk::Format::R16G16B16A16_SFLOAT], true, true)
            .expect("dual-source + early-z patch");
        let mut saw_loc0_idx0 = false;
        let mut saw_loc0_idx1 = false;
        let mut saw_v2_private = false;
        let mut saw_early_z = false;
        let mut i = 5;
        while i < patched.len() {
            let n = (patched[i] >> 16) as usize;
            let op = patched[i] & 0xFFFF;
            let a = &patched[i + 1..i + n];
            if op == OP_DECORATE && a.len() == 3 && a[1] == DEC_INDEX {
                if a[0] == v_out0 && a[2] == 0 { saw_loc0_idx0 = true; }
                if a[0] == v_out1 && a[2] == 1 { saw_loc0_idx1 = true; }
            }
            if op == OP_DECORATE && a.len() == 3 && a[1] == DEC_LOCATION && a[0] == v_out1 {
                assert_eq!(a[2], 0, "src1 must be remapped to Location 0");
            }
            if op == OP_VARIABLE && a.len() >= 3 && a[1] == v_out2 && a[2] == SC_PRIVATE {
                saw_v2_private = true;
            }
            if op == OP_EXECUTION_MODE && a.len() >= 2 && a[1] == EXEC_MODE_EARLY_FRAGMENT_TESTS {
                saw_early_z = true;
            }
            i += n;
        }
        assert!(saw_loc0_idx0, "src0 should have Index 0");
        assert!(saw_loc0_idx1, "src1 should have Index 1");
        assert!(saw_v2_private, "Location 2 should be demoted to Private");
        assert!(saw_early_z, "EarlyFragmentTests should be injected");
        assert!(has_dual_source_output(&patched), "already-remapped dual-source output stays recognized");
        assert_eq!(remap_dual_source_output(&patched), None);
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.4", "-"])
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            let bytes: Vec<u8> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = child.stdin.take().unwrap().write_all(&bytes);
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "spirv-val failed: {}", String::from_utf8_lossy(&out.stderr));
        }
    }

    #[test]
    fn eds_canonical_state_and_topology_collapse_dynamic_variants() {
        let mut a = GraphicsState::default();
        a.cull_mode = 2;
        a.front_counter_clockwise = true;
        a.depth_enable = true;
        a.depth_write = true;
        a.depth_func = 5;
        a.stencil_enable = true;
        a.stencil_read_mask = 0x3F;
        a.stencil_write_mask = 0x0F;
        a.stencil_front = StencilFace { fail: 2, depth_fail: 3, pass: 4, func: 3 };
        a.depth_bias = true;
        a.depth_bounds = true;
        a.rasterizer_discard = true;

        let mut b = GraphicsState::default();
        b.cull_mode = 3;
        b.depth_enable = false;
        b.stencil_enable = false;

        assert_eq!(canonical_eds_state(&a), canonical_eds_state(&b));

        // Static fields (blend, depth_clip, polygon_mode, depth_before_shader) stay distinct.
        let mut c = b;
        c.depth_clip = false;
        assert_ne!(canonical_eds_state(&b), canonical_eds_state(&c));
        let mut d = b;
        d.polygon_mode = 1;
        assert_ne!(canonical_eds_state(&b), canonical_eds_state(&d));
        let mut e = b;
        e.depth_before_shader = true;
        assert_ne!(canonical_eds_state(&b), canonical_eds_state(&e));

        // Topology classes collapse within class but stay separated across classes.
        assert_eq!(canonical_topology(vk::PrimitiveTopology::TRIANGLE_STRIP), vk::PrimitiveTopology::TRIANGLE_LIST);
        assert_eq!(canonical_topology(vk::PrimitiveTopology::LINE_STRIP), vk::PrimitiveTopology::LINE_LIST);
        assert_eq!(canonical_topology(vk::PrimitiveTopology::POINT_LIST), vk::PrimitiveTopology::POINT_LIST);
        assert_eq!(canonical_topology(vk::PrimitiveTopology::PATCH_LIST), vk::PrimitiveTopology::PATCH_LIST);
        assert_ne!(canonical_topology(vk::PrimitiveTopology::LINE_LIST), vk::PrimitiveTopology::TRIANGLE_LIST);

        // Dynamic state list includes PRIMITIVE_TOPOLOGY only when allowed.
        let with_topo = dynamic_states_for(&a, true, true);
        let no_topo = dynamic_states_for(&a, true, false);
        assert!(with_topo.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
        assert!(!no_topo.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
        assert!(no_topo.contains(&vk::DynamicState::CULL_MODE));
        assert!(no_topo.contains(&vk::DynamicState::DEPTH_TEST_ENABLE));
        assert!(no_topo.contains(&vk::DynamicState::STENCIL_OP));
        assert!(no_topo.contains(&vk::DynamicState::DEPTH_BIAS_ENABLE));
        assert!(no_topo.contains(&vk::DynamicState::RASTERIZER_DISCARD_ENABLE));
    }

    #[test]
    fn spirv_uses_subgroup_ops_detects_capabilities_and_builtins() {
        let build = |caps: &[u32], builtins: &[u32]| {
            let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 16, 0];
            for &cap in caps {
                w.push((2 << 16) | OP_CAPABILITY);
                w.push(cap);
            }
            w.push((3 << 16) | 14); // OpMemoryModel Logical GLSL450
            w.extend_from_slice(&[0, 1]);
            for (idx, &bi) in builtins.iter().enumerate() {
                w.push((4 << 16) | OP_DECORATE);
                w.push(10 + idx as u32);
                w.push(DEC_BUILTIN);
                w.push(bi);
            }
            w.push((5 << 16) | OP_FUNCTION);
            w.extend_from_slice(&[2, 1, 0, 3]);
            w
        };

        // 1. Minimal SPIR-V with only Capability Shader -> false.
        assert!(!spirv_uses_subgroup_ops(&build(&[1], &[])));
        assert!(!spirv_uses_subgroup_ops(&make_test_fs(&[0], false)));
        // Capability ShaderLayer (69) is not a subgroup capability -> false.
        assert!(!spirv_uses_subgroup_ops(&build(&[1, 69], &[])));

        // 2. Subgroup-size-dependent capabilities (Groups, GroupNonUniformVote..Clustered,
        //    GroupNonUniformPartitionedNV, bare GroupNonUniform without quad caps) -> true.
        assert!(spirv_uses_subgroup_ops(&build(&[1, 18], &[])));
        assert!(spirv_uses_subgroup_ops(&build(&[1, 61], &[])));
        assert!(spirv_uses_subgroup_ops(&build(&[1, 62], &[])));
        assert!(spirv_uses_subgroup_ops(&build(&[1, 64], &[])));
        assert!(spirv_uses_subgroup_ops(&build(&[1, 67], &[])));
        assert!(spirv_uses_subgroup_ops(&build(&[1, 5297], &[])));

        // 3. Wave-size-independent 2x2 quad capabilities (GroupNonUniformQuad = 68,
        //    QuadControlKHR = 5087, with or without prerequisite GroupNonUniform = 61) -> false.
        assert!(!spirv_uses_subgroup_ops(&build(&[1, 68], &[])));
        assert!(!spirv_uses_subgroup_ops(&build(&[1, 5087], &[])));
        assert!(!spirv_uses_subgroup_ops(&build(&[1, 61, 68, 5087], &[])));

        // 4. OpDecorate BuiltIn SubgroupSize (36) / SubgroupLocalInvocationId (41) -> true.
        assert!(spirv_uses_subgroup_ops(&build(&[1], &[36])));
        assert!(spirv_uses_subgroup_ops(&build(&[1], &[41])));
        // Non-subgroup BuiltIn (FragCoord = 15) -> false.
        assert!(!spirv_uses_subgroup_ops(&build(&[1], &[15])));

        // Empty / malformed / truncated SPIR-V conservatively returns true.
        assert!(spirv_uses_subgroup_ops(&[]));
        assert!(spirv_uses_subgroup_ops(&[0xDEAD_BEEF, 0, 0, 0, 0]));
        assert!(spirv_uses_subgroup_ops(&[0x0723_0203, 0x0001_0600, 0, 16, 0, (4 << 16) | OP_DECORATE]));
    }
}
