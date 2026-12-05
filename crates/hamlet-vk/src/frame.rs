//! API-neutral command stream recorded by the D3D12.X frontend and replayed by
//! [`crate::VkPresenter`] once per presented frame.

/// One vertex-buffer binding (`D3D12_VERTEX_BUFFER_VIEW`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

/// A D3D12 texture resource the presenter backs with its own `VkImage`: a render target,
/// a depth buffer, or a render target that is also sampled.
///
/// `key` identifies the resource (the title's `ID3D12Resource*`); the first command naming a
/// key creates its image, later ones reuse it. `srv_index` (when non-zero) is the index in
/// set 1 binding 1 (`MimgDim::D2` sampled images) the frontend wrote into the resource's SRV
/// slots, so a shader sampling the resource reads exactly the image draws rendered into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RenderTargetDesc {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub dxgi_format: u32,
    pub srv_index: u32,
    /// Depth/stencil resource (`D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`).
    pub is_depth: bool,
    /// Array layers of the resource (`DepthOrArraySize` of a 2D texture; 0 = 1).
    pub array_size: u16,
    /// Array slice the RTV / DSV renders into (`FirstArraySlice`; image identity ignores it).
    pub slice: u16,
    /// Mip levels of the backing `VkImage` (0 or 1 = single mip; >1 = real multi-mip target/UAV).
    pub mips: u16,
}

/// Key bit of the colour storage image that stands for depth-plane UAVs of a depth target (m6 p3i;
/// title resource pointers stay far below bit 61).
pub const DEPTH_STORAGE_TAG: u64 = 1 << 62;
/// Key bit of the `R8_UINT` storage image that stands for stencil-plane UAVs of a depth-stencil
/// target (m6 p3m6: `D16_UNORM_S8_UINT` / `D32_FLOAT_S8X24_UINT` stencil UAV).
pub const STENCIL_STORAGE_TAG: u64 = 1 << 61;

impl RenderTargetDesc {
    /// Array layers of the image (at least 1).
    pub fn layers(&self) -> u32 {
        (self.array_size as u32).max(1)
    }

    /// Mip levels of the image (at least 1).
    pub fn mip_levels(&self) -> u32 {
        (self.mips as u32).max(1)
    }
}

/// Key bits of the presenter image that stands for mip `m > 0` of a multi-mip UAV texture
/// (m6 p3m4): `key | m << MIP_KEY_SHIFT`. Each mip of such a UAV texture is its own
/// single-mip image so every existing barrier and view keeps covering one level; mip 0 keeps
/// the plain key.
pub const MIP_KEY_SHIFT: u32 = 56;

/// Presenter image key of mip `mip` of resource `key` (`key` itself for mip 0).
pub fn mip_key(key: u64, mip: u32) -> u64 {
    if mip == 0 { key } else { key | (mip.min(15) as u64) << MIP_KEY_SHIFT }
}

/// A block-compressed (BC) sampled texture the presenter owns: filled by GPU copies of raw
/// BC blocks out of UAV textures (m6 p3m4). `key` is a frontend-unique id (not the title's
/// resource pointer, which can be reused). All mips and layers exist; the bindless slots of
/// the resource's SRVs sample it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BcImageDesc {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    pub dxgi_format: u32,
}

/// One recorded graphics/compute command, in submission order.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordedCmd {
    /// Clear of a render target the frontend could not resolve to a resource: clears the
    /// swapchain image of the legacy (no render target bound) path.
    ClearRenderTarget { rgba: [f32; 4] },
    /// `OMSetRenderTargets`: following draws render into these images (an empty `colors`
    /// list with no depth returns to the swapchain path).
    SetRenderTargets { colors: Vec<RenderTargetDesc>, depth: Option<RenderTargetDesc> },
    /// `ClearRenderTargetView` of a resolved render target (raw 32-bit lane bit patterns so
    /// integer / sentinel clears like `0xFFFFFFFF` on `R32_UINT` are preserved verbatim).
    /// `rects` holds `[left, top, right, bottom]` clear rectangles (empty = full attachment).
    ClearTarget { target: RenderTargetDesc, rgba_bits: [u32; 4], rects: Vec<[i32; 4]> },
    /// `ClearDepthStencilView` (`flags`: bit 0 depth, bit 1 stencil; `rects` empty = full).
    ClearDepthStencil { target: RenderTargetDesc, flags: u32, depth: f32, stencil: u8, rects: Vec<[i32; 4]> },
    /// `PresentX` plane 0: the image to show, with its source rectangle
    /// `[left, top, right, bottom]` (scaled to the window).
    PresentSource { target: RenderTargetDesc, src_rect: [i32; 4] },
    SetViewport { x: f32, y: f32, w: f32, h: f32, min_depth: f32, max_depth: f32 },
    SetScissor { left: i32, top: i32, right: i32, bottom: i32 },
    SetPrimitiveTopology(u32),
    SetPipelineState(usize),
    SetVertexBuffers { start_slot: u32, views: Vec<VertexBufferView> },
    SetIndexBuffer { buffer_location: u64, size_in_bytes: u32, format: u32 },
    DrawInstanced { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexedInstanced { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    /// `ExecuteIndirect` with a single `DRAW` (`indexed = false`, 16-byte
    /// `VkDrawIndirectCommand` layout) or `DRAW_INDEXED` (20-byte `VkDrawIndexedIndirectCommand`)
    /// argument: up to `max_count` commands `stride` bytes apart at host address `args`. With
    /// `count_args != 0` the command count is the `u32` there (clamped to `max_count`). Drawn with
    /// the bound graphics PSO, user SGPRs and index buffer.
    DrawIndirect { args: u64, max_count: u32, stride: u32, indexed: bool, count_args: u64 },
    /// `ExecuteIndirect` with a single `DISPATCH` / `X_DISPATCH_L2` argument: `max_count` 12-byte
    /// group counts (`VkDispatchIndirectCommand` layout) `stride` bytes apart at host address
    /// `args`, run with the bound compute PSO and user SGPRs.
    DispatchIndirect { args: u64, max_count: u32, stride: u32 },
    /// m6 p3i: copy between depth target `depth` (its depth aspect) and the colour storage image
    /// standing for its UAVs (key `depth | DEPTH_STORAGE_TAG`): `to_storage` before a dispatch
    /// that binds such a UAV, back into the depth image after it. Vulkan has no depth storage
    /// images; the title writes a depth-stencil resource through a UAV (the deferred-lighting
    /// classification depth) and then depth-tests against it.
    SyncDepthStorage { depth: u64, to_storage: bool },
    /// `ExecuteIndirect` with a single `DISPATCH_MESH` argument: `max_count` 12-byte group counts
    /// (`VkDrawMeshTasksIndirectCommandEXT` layout) `stride` bytes apart at host address `args`
    /// (`count_args != 0`: the `u32` count there, clamped to `max_count`), drawn with the bound
    /// mesh PSO (`vkCmdDrawMeshTasksIndirect[Count]EXT`).
    DrawMeshTasksIndirect { args: u64, max_count: u32, stride: u32, count_args: u64 },
    /// `DispatchMesh(x, y, z)` with the bound mesh PSO.
    DrawMeshTasks { x: u32, y: u32, z: u32 },
    /// User SGPRs (and page-table / shader id) for the following compiled graphics draws;
    /// pushed as [`AbiPushConstants`] before every draw that runs a compiled pipeline.
    SetGraphicsUserSgprs { sgprs: [u32; 16], page_table_bda: u64, shader_id: u32 },
    /// Compute pipeline (the title's PSO pointer) for the following `Dispatch` commands.
    /// Compute and graphics bindings are independent, as in D3D12.
    SetComputePipelineState(usize),
    /// User SGPRs for the following compiled dispatches (pushed as [`AbiPushConstants`]).
    SetComputeUserSgprs { sgprs: [u32; 16], page_table_bda: u64, shader_id: u32 },
    /// Queue-ordered change of guest page-table entries (`CopyPageMappings*X` /
    /// `ClearPageMappingsX`): applied on the GPU timeline at this point of the stream, with a
    /// barrier before the next draw or dispatch. `no_hazard` mirrors the title's flag (Hamlet
    /// still emits the barrier).
    RemapGuestPages { remaps: Vec<GuestPageRemap>, no_hazard: bool },
    /// Queue-ordered direct page-table overrides (`(guest_page, device_address)`) emitted when
    /// BVH acceleration structure pages are mirrored into ReBAR `DEVICE_LOCAL` VRAM.
    UpdatePageTableEntries(Vec<(u32, u64)>),
    /// Explicit D3D12 / D3D12.X GPU barrier (`Barrier`, `ResourceBarrier[X]`, `FlushPipelineX`,
    /// `Sync*OfPipeX`, `Wait*BitValueX`): orders subsequent compute/indirect work after prior
    /// GPU writes without forcing a barrier between independent consecutive dispatches.
    GpuBarrier,
    /// Compute-only title barrier (`COMPUTE_SHADING | RAYTRACING -> COMPUTE_SHADING | RAYTRACING`):
    /// orders dependent compute dispatches without draining unrelated graphics passes.
    ComputeBarrier,
    /// `CopyBufferRegion` / `CopyResource` between host (title) ranges: `vkCmdCopyBuffer` at this
    /// point of the stream, so the copy is ordered with the GPU work around it (m6 p3c P2).
    CopyBuffer { src_host: u64, dst_host: u64, bytes: u64 },
    /// `CopyResource[X]` / `CopyTextureRegion[X]` between presenter-owned GPU target images:
    /// `vkCmdCopyImage` in stream order with Sync2 barriers (m6 p3d).
    CopyImage {
        src: RenderTargetDesc,
        dst: RenderTargetDesc,
        src_offset: [u32; 2],
        dst_offset: [u32; 2],
        extent: [u32; 2],
        src_layer: u16,
        dst_layer: u16,
    },
    /// m6 p3m4: raw BC blocks out of a presenter UAV image (one texel = one block, any
    /// `R32G32[B32A32]_UINT` mip image) into mip `dst_mip` / layer `dst_layer` of a GPU-owned BC
    /// image, through the frame's transfer scratch buffer. `src_offset` / `extent` are in
    /// source texels (= blocks); `dst_offset` in destination texels (a multiple of 4).
    CopyImageToBc {
        src: RenderTargetDesc,
        dst: BcImageDesc,
        src_offset: [u32; 2],
        dst_offset: [u32; 2],
        extent: [u32; 2],
        src_layer: u16,
        dst_mip: u32,
        dst_layer: u32,
    },
    /// m6 p3m4: whole-mip copy between two GPU-owned BC images of the same format.
    CopyBcImage { src: BcImageDesc, dst: BcImageDesc, src_mip: u32, dst_mip: u32, src_layer: u32, dst_layer: u32 },
    /// `CopyTextureRegion[X]` from a presenter-owned GPU target image into an imported host
    /// buffer (`vkCmdCopyImageToBuffer` in stream order, e.g. HDR luminance readback).
    CopyImageToBuffer {
        src: RenderTargetDesc,
        src_offset: [u32; 2],
        extent: [u32; 2],
        src_layer: u16,
        dst_host: u64,
        dst_bytes: u64,
        row_texels: u32,
    },
    /// `OMSetStencilRef`: the stencil reference of the following draws (dynamic state).
    SetStencilRef(u32),
    /// `OMSetBlendFactor`: the blend constants of the following draws (dynamic state).
    SetBlendFactor([f32; 4]),
    /// `RSSetDepthBiasX`: polygon offset of the following draws (dynamic state of pipelines
    /// with [`crate::pipeline::GraphicsState::depth_bias`]).
    SetDepthBias { constant: f32, clamp: f32, slope: f32 },
    /// `OMSetDepthBounds` / `OMSetDepthBoundsX`: depth bounds of the following draws (dynamic
    /// state of pipelines with [`crate::pipeline::GraphicsState::depth_bounds`]; m6 p3m12).
    SetDepthBounds { min: f32, max: f32 },
    /// `SetPixelShaderDepthForceZOrderX`: when `true`, graphics/mesh pipelines built for
    /// following draws inject `EarlyFragmentTests` into their fragment SPIR-V (m6 p3m14a).
    SetForceEarlyZ(bool),
    /// `BeginQuery(heap, type, index)`: starts an occlusion query (`type` 0 = OCCLUSION,
    /// 1 = BINARY_OCCLUSION) scoped to the active/next dynamic rendering pass (m6 p3m14a).
    BeginQuery { heap: u64, query_type: u32, index: u32 },
    /// `EndQuery(heap, type, index)`: closes the active occlusion query (m6 p3m14a).
    EndQuery { heap: u64, query_type: u32, index: u32 },
    /// `ResolveQueryData`: copies `num_queries` 64-bit results from `(heap, start_index..)` into
    /// guest buffer at host VA `dst_host` (m6 p3m14a).
    ResolveQueryData { heap: u64, query_type: u32, start_index: u32, num_queries: u32, dst_host: u64 },
    /// Inline GPU compute BLAS leaf + Box32 refit batch (spliced between GPU skinning and RT).
    RefitBlasBatch(Vec<crate::bvh_refit::BlasRefitJob>),
    /// Inline GPU compute TLAS Box32 AABB refit batch (updates TLAS AABBs from GPU-refitted BLASes).
    RefitTlasBatch(Vec<crate::bvh_refit::TlasRefitJob>),
    /// Hardware RT (`HAMLET_HW_RT=1`): build one or more Vulkan `VK_KHR_acceleration_structure`
    /// BLASes and upload their `(geom_idx, prim_idx) -> guest tri_ptr` leaf maps.
    HwRtBuildBlasBatch(Vec<crate::hw_rt::HwBlasBuildJob>),
    /// Hardware RT (`HAMLET_HW_RT=1`): O(1) BLAS handle copy (`CopyRaytracingAccelerationStructure`).
    HwRtCopyBlas { dst_gva: u64, src_gva: u64 },
    /// Hardware RT (`HAMLET_HW_RT=1`): build one Vulkan `VK_KHR_acceleration_structure` TLAS and
    /// update `HwTlasTable` inline via `vkCmdUpdateBuffer`.
    HwRtBuildTlas(crate::hw_rt::HwTlasBuildJob),
}

/// One run of guest page-table entries: `dst_page .. dst_page + count` take the entries of
/// `src_page .. src_page + count` (`src_page == 0` = unmap to the null page; page 0 is never
/// handed out by [`crate::GuestAliasSpace`]). `constant` maps every destination page to
/// `src_page` itself (a `CONSTANT` range).
///
/// `src_host != 0` (m6 p3f): the source is the host address of a pool page that has no guest
/// alias (the destination is a virtual region of the high window); the presenter imports the
/// pool memory and writes its device addresses. `src_page` is ignored then.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GuestPageRemap {
    pub dst_page: u32,
    pub src_page: u32,
    pub count: u32,
    pub constant: bool,
    pub src_host: u64,
}

/// The 112-byte push-constant block every `hamlet-spv` compiled shader declares
/// (`offset = 0`, `VERTEX | FRAGMENT | COMPUTE`), mirrored member for member.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbiPushConstants {
    /// +0: GPU BDA of the guest page table.
    pub page_table_bda: u64,
    /// +8: GPU BDA of the diagnostics buffer (0 = none).
    pub diag_bda: u64,
    /// +16
    pub arg0_va: u64,
    /// +24
    pub arg1_va: u64,
    /// +32
    pub param0: u32,
    /// +36
    pub param1: u32,
    /// +40
    pub shader_id: u32,
    /// +44
    pub flags: u32,
    /// +48..+112: hardware user SGPRs 0..15.
    pub user_sgprs: [u32; 16],
}

/// Size of [`AbiPushConstants`] in bytes.
pub const ABI_PUSH_CONSTANT_BYTES: u32 = 112;
const _: () = assert!(size_of::<AbiPushConstants>() == ABI_PUSH_CONSTANT_BYTES as usize);

impl AbiPushConstants {
    /// Raw bytes for `vkCmdPushConstants`.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `repr(C)`, plain integers, no padding (asserted size == sum of members).
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// Everything executed on the direct queue between two `PresentX` calls.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecordedFrame {
    /// Monotonic index of this frame (0-based, assigned by the frontend).
    pub index: u64,
    pub cmds: Vec<RecordedCmd>,
}

impl RecordedFrame {
    /// The last legacy (unresolved-target) clear colour recorded this frame, if any.
    pub fn last_clear(&self) -> Option<[f32; 4]> {
        self.cmds.iter().rev().find_map(|c| match c {
            RecordedCmd::ClearRenderTarget { rgba } => Some(*rgba),
            _ => None,
        })
    }

    /// The `PresentX` source of this frame, if the frontend resolved one.
    pub fn present_source(&self) -> Option<(RenderTargetDesc, [i32; 4])> {
        self.cmds.iter().rev().find_map(|c| match c {
            RecordedCmd::PresentSource { target, src_rect } => Some((*target, *src_rect)),
            _ => None,
        })
    }

    /// Number of `Dispatch` commands.
    pub fn dispatch_count(&self) -> usize {
        self.cmds.iter().filter(|c| matches!(c, RecordedCmd::Dispatch { .. })).count()
    }

    /// Number of `DrawInstanced` + `DrawIndexedInstanced` + indirect draw commands.
    pub fn draw_count(&self) -> usize {
        self.cmds
            .iter()
            .filter(|c| {
                matches!(
                    c,
                    RecordedCmd::DrawInstanced { .. }
                        | RecordedCmd::DrawIndexedInstanced { .. }
                        | RecordedCmd::DrawIndirect { .. }
                        | RecordedCmd::DrawMeshTasksIndirect { .. }
                        | RecordedCmd::DrawMeshTasks { .. }
                )
            })
            .count()
    }
}
