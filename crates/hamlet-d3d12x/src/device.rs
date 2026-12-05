//! `ID3D12Device` .. `ID3D12Device11` proxy (96 slots; 80..95 reserved for console
//! extensions, all logged). See [`crate::proxy`] for the layout source and struct-return ABI.

use crate::capture::CapturedStage;
use crate::cmd::{self, CommandListState, QueueState};
use crate::com::*;
use crate::proxy::{self, ProxyState, define_fallback, fallback_slots, hand_out, iface, null_out, rec, rt};
use crate::pso::{self, PsoState, StateObjectDesc};
use crate::resource::{self, ResourcePlacement};
use crate::trace;
use crate::D3D12XRuntime;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

define_fallback!(device_unimpl_slot, device_named_slot, iface::DEVICE);

macro_rules! set_named {
    ($t:ident, $f:ident; $($n:literal)*) => { $( $t[$n] = $f::<$n> as *const (); )* };
}

/// Non-zero prebuild sizes so caller allocations succeed (no BVH is built yet).
pub const PREBUILD_SIZE_BYTES: u64 = 64 * 1024;

/// Fill a `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`.
///
/// # Safety
/// `out` must be null or writable for 24 bytes.
pub unsafe fn write_prebuild_info(out: *mut RaytracingPrebuildInfo) {
    if out.is_null() {
        return;
    }
    unsafe {
        *out = RaytracingPrebuildInfo {
            result_data_max_size_in_bytes: PREBUILD_SIZE_BYTES,
            scratch_data_size_in_bytes: PREBUILD_SIZE_BYTES,
            update_scratch_data_size_in_bytes: PREBUILD_SIZE_BYTES,
        }
    };
}

// ---------------------------------------------------------------------------------------------
// Descriptor records written into descriptor-heap memory
// ---------------------------------------------------------------------------------------------

/// What a view-creation call stores in its descriptor slot (first `increment` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DescriptorRecord {
    pub tag: u32,
    pub format: u32,
    pub gpu_va: u64,
    pub size: u64,
    pub resource: u64,
    /// RTV / DSV: `FirstArraySlice` of an array view (0 otherwise). Only RTV / DSV heaps
    /// (112 / 128-byte increments) keep these last 8 bytes.
    pub first_slice: u32,
    /// DSV: `D3D12_DSV_FLAGS` (1 read-only depth, 2 read-only stencil).
    pub dsv_flags: u32,
}

pub const DESC_TAG_CBV: u32 = 1;
pub const DESC_TAG_SRV: u32 = 2;
pub const DESC_TAG_UAV: u32 = 3;
pub const DESC_TAG_RTV: u32 = 4;
pub const DESC_TAG_DSV: u32 = 5;
pub const DESC_TAG_SAMPLER: u32 = 6;

impl D3D12XRuntime {
    /// Write a descriptor record at a CPU descriptor handle, only if it lies inside a live
    /// descriptor heap. Returns `false` for handles we do not own.
    pub(crate) fn write_descriptor(&self, dest: u64, heap_type: u32, r: DescriptorRecord) -> bool {
        let inc = resource::descriptor_increment(heap_type) as usize;
        let n = inc.min(std::mem::size_of::<DescriptorRecord>());
        let ok = self
            .reg
            .with_valid_descriptor_range(dest as usize, inc, || unsafe {
                std::ptr::copy_nonoverlapping(&r as *const _ as *const u8, dest as *mut u8, n);
            })
            .is_some();
        if !ok {
            self.telemetry.record("ID3D12Device::DescriptorWrite(foreign-handle)");
        }
        ok
    }

    /// Write one 32-byte CBV/SRV/UAV slot: 16 native descriptor bytes + 16 bookkeeping bytes
    /// (`+16` host address or resource, `+24` tag). Nothing in it is relative to the slot's
    /// own address, so the title may copy it anywhere.
    pub(crate) fn write_view_slot(&self, dest: u64, native: [u64; 2], extra: u64, tag: u32) -> bool {
        let q = [native[0], native[1], extra, tag as u64];
        let ok = self
            .reg
            .with_valid_descriptor_range(dest as usize, 32, || unsafe {
                std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, dest as *mut u8, 32);
            })
            .is_some();
        if !ok {
            self.telemetry.record("ID3D12Device::DescriptorWrite(foreign-handle)");
        }
        ok
    }

    /// Image of texture resource `res` as the presenter keys it (`None` unless a 2D texture).
    pub(crate) fn target_desc(&self, res: *mut c_void, depth: bool) -> Option<hamlet_vk::RenderTargetDesc> {
        let rs = self.resource_state(res)?;
        if rs.desc.dimension != RESOURCE_DIMENSION_TEXTURE2D {
            return None;
        }
        let key = res as u64;
        // Non-raw-block 2D targets (including multi-mip depth pyramids) get a real multi-mip
        // VkImage; raw-block BC encoder UAVs (`3 | 17`) keep per-mip single-mip images via `mip_key`.
        let mips = if matches!(rs.desc.format, 3 | 17) {
            1
        } else {
            resource::mip_count(&rs.desc.base()).min(16) as u16
        };
        Some(hamlet_vk::RenderTargetDesc {
            key,
            width: rs.desc.width.min(u32::MAX as u64) as u32,
            height: rs.desc.height,
            dxgi_format: rs.desc.format,
            // Depth targets get a real frontend index too (prep H §2.2): their presenter image
            // has a depth-aspect SRV view (`HAMLET_DEPTH_SRV=0`: index 0, the white default).
            // m6 p3j: a colour UAV image takes one index for its SRV and its storage slot.
            srv_index: if depth && !hamlet_vk::targets::depth_srv_enabled() {
                0
            } else if !depth && rs.desc.flags & RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != 0 && rs.desc.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL == 0 {
                self.gpu.uav_index(key)
            } else {
                self.gpu.texture_index(key)
            },
            is_depth: depth,
            array_size: rs.desc.depth_or_array_size.max(1),
            slice: 0,
            mips,
        })
    }

    /// Bindless image index for an SRV of `res`: render targets get their frontend index (and
    /// their image is queued so it exists before it is sampled); other 2D textures with
    /// readable texels get a frontend index whose image the presenter uploads from the
    /// resource's memory (and re-uploads when it changes); everything else reads index 0,
    /// the presenter's default texture.
    ///
    /// `view` is the SRV desc, if one was given. Every `0` return is counted by reason
    /// ([`crate::texsrc::TexSourceState::fallback`]).
    fn texture_view_index(&self, res: *mut c_void, view: Option<crate::texsrc::SrvView>) -> u32 {
        let Some(rs) = self.resource_state(res) else {
            self.texsrc.fallback(res as u64, "no-resource", None);
            return 0;
        };
        let desc = rs.desc.base();
        if rs.desc.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0 {
            // The depth target's presenter image, sampled through its depth- or stencil-aspect view.
            if hamlet_vk::targets::depth_srv_enabled()
                && let Some(d) = self.target_desc(res, true)
                && d.srv_index != 0
            {
                self.texsrc.depth_views.fetch_add(1, Ordering::Relaxed);
                self.gpu.queue_target(d);
                if view.is_some_and(|v| v.is_stencil_view()) {
                    let slot = self.gpu.target_stencil_alias_index(d);
                    if slot != 0 {
                        return slot;
                    }
                }
                let total_mips = d.mip_levels();
                let first_mip = view.map_or(0, |v| v.most_detailed).min(total_mips.saturating_sub(1));
                let mip_count = match view.map(|v| v.mip_levels) {
                    None | Some(0) | Some(u32::MAX) => total_mips.saturating_sub(first_mip).max(1),
                    Some(n) => n.min(total_mips.saturating_sub(first_mip)).max(1),
                };
                if total_mips > 1 && (first_mip > 0 || mip_count < total_mips) {
                    let slot = self.gpu.target_alias_index(
                        crate::gpu::PendingTargetAliasKind::TargetMip {
                            desc: d,
                            first_mip: first_mip as u16,
                            mip_count: mip_count as u16,
                        },
                        d.dxgi_format,
                    );
                    if slot != 0 {
                        return slot;
                    }
                }
                return d.srv_index;
            }
            self.texsrc.fallback(res as u64, "depth", Some(&desc));
            return 0;
        }
        let req_fmt = view.map(|v| v.format).filter(|&f| f != 0).unwrap_or(desc.format);
        // Render targets and UAV textures live in presenter images (GPU writes never reach
        // title memory); so does a texture placed over a render target or UAV's memory.
        if rs.desc.flags & (RESOURCE_FLAG_ALLOW_RENDER_TARGET | RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
            return self.target_srv_index_for(res, req_fmt, view);
        }
        if let Some(target) = self.resolve_target_at(rs.gpu_va, &desc, res as u64) {
            return self.target_srv_index_for(target as *mut c_void, req_fmt, view);
        }
        // m6 p3j: a sampled 3D texture (colour-grading LUT) gets a volume image filled from
        // its memory.
        if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
            return match rs.backing.cpu() {
                Some((ptr, len)) => self.sampled_volume_index(res as u64, &desc, ptr as u64, len as u64),
                None => {
                    self.texsrc.fallback(res as u64, "3d", Some(&desc));
                    0
                }
            };
        }
        // A non-default view (other mips / slices) gets its own key and image.
        let key = res as u64 | view.map_or(0, |v| v.variant(&desc)) << 48;
        let made = match rs.backing.cpu() {
            Some((ptr, len)) => sampled_texture(key, Some(res as u64), &desc, view, ptr as u64, len as u64),
            // Reserved: texels are gathered from the pool pages mapped into it at upload time.
            None => sampled_texture(key, Some(res as u64), &desc, view, rs.gpu_va, rs.size).map(|mut t| {
                t.pages = true;
                t
            }),
        };
        match made {
            Ok(mut t) => {
                let ts = &self.texsrc;
                if t.layers > 1 {
                    ts.array_views.fetch_add(1, Ordering::Relaxed);
                }
                if t.plan.is_tiled() {
                    ts.tiled_views.fetch_add(1, Ordering::Relaxed);
                }
                if t.pages {
                    ts.page_views.fetch_add(1, Ordering::Relaxed);
                }
                if !t.pages || ts.any_mapped(t.ptr, t.bytes) {
                    t.dirty = true;
                }
                match self.gpu.track_sampled(t) {
                    0 => {
                        ts.fallback(res as u64, "exhausted", Some(&desc));
                        0
                    }
                    i => i,
                }
            }
            Err(reason) => {
                self.texsrc.fallback(res as u64, reason, Some(&desc));
                0
            }
        }
    }

    /// Resolve a live render-target or UAV resource placed at `va` matching `desc`'s shape
    /// (excluding `exclude` when non-zero), avoiding collisions across transient placed heaps.
    pub(crate) fn resolve_target_at(&self, va: u64, desc: &ResourceDesc, exclude: u64) -> Option<u64> {
        let want_depth = desc.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0;
        let mut fallback_2d = None;
        for cand in self.gpu.targets_at(va) {
            if cand == exclude {
                continue;
            }
            let Some(rs) = self.resource_state(cand as *mut c_void) else { continue };
            let c = &rs.desc;
            if c.dimension != desc.dimension {
                continue;
            }
            let cand_depth = c.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0;
            if cand_depth != want_depth {
                continue;
            }
            let exact = c.width == desc.width
                && c.height == desc.height
                && (c.dimension != RESOURCE_DIMENSION_TEXTURE3D || c.depth_or_array_size == desc.depth_or_array_size);
            if exact {
                return Some(cand);
            }
            if fallback_2d.is_none()
                && !want_depth
                && c.dimension == RESOURCE_DIMENSION_TEXTURE2D
                && c.flags & RESOURCE_FLAG_ALLOW_RENDER_TARGET != 0
                && desc.flags & RESOURCE_FLAG_ALLOW_RENDER_TARGET != 0
            {
                fallback_2d = Some(cand);
            }
        }
        fallback_2d
    }

    /// Frontend bindless index of texture `res`'s presenter image (queued for creation),
    /// allocating a `SAMPLED`-only alias slot when `req_fmt` requests a compatible different
    /// Vulkan format (e.g. `R32_UINT` UAV -> `R9G9B9E5_SHAREDEXP`) or when `view` selects a
    /// non-default mip sub-range of a multi-mip target.
    fn target_srv_index_for(&self, res: *mut c_void, req_fmt: u32, view: Option<crate::texsrc::SrvView>) -> u32 {
        match self.target_desc(res, false) {
            Some(d) => {
                self.gpu.queue_target(d);
                let total_mips = d.mip_levels();
                let first_mip = view.map_or(0, |v| v.most_detailed).min(total_mips.saturating_sub(1));
                let mip_count = match view.map(|v| v.mip_levels) {
                    None | Some(0) | Some(u32::MAX) => total_mips.saturating_sub(first_mip).max(1),
                    Some(n) => n.min(total_mips.saturating_sub(first_mip)).max(1),
                };
                let mip_subrange = total_mips > 1 && (first_mip > 0 || mip_count < total_mips);
                let fmt_alias = req_fmt != 0
                    && req_fmt != d.dxgi_format
                    && matches!(
                        (
                            hamlet_vk::targets::vk_target_format(d.dxgi_format, false),
                            hamlet_vk::targets::vk_target_format(req_fmt, false),
                        ),
                        (Some(base_vk), Some(req_vk)) if hamlet_vk::targets::sampled_alias_compatible(base_vk, req_vk)
                    );
                if mip_subrange {
                    let alias_fmt = if fmt_alias { req_fmt } else { d.dxgi_format };
                    let slot = self.gpu.target_alias_index(
                        crate::gpu::PendingTargetAliasKind::TargetMip {
                            desc: d,
                            first_mip: first_mip as u16,
                            mip_count: mip_count as u16,
                        },
                        alias_fmt,
                    );
                    if slot != 0 {
                        return slot;
                    }
                } else if fmt_alias {
                    let slot = self.gpu.target_alias_index(crate::gpu::PendingTargetAliasKind::Target(d), req_fmt);
                    if slot != 0 {
                        return slot;
                    }
                }
                d.srv_index
            }
            None => {
                let Some(vd) = self.volume_desc(res, false) else {
                    return 0;
                };
                self.gpu.queue_volume(vd);
                let base_idx = vd.srv_index.max(vd.storage_index);
                let base_dxgi = vd.dxgi_format & !hamlet_vk::textures::DXGI_1D_FLAG;
                if req_fmt != 0 && req_fmt != base_dxgi {
                    if let (Some(base_vk), Some(req_vk)) = (
                        hamlet_vk::targets::vk_target_format(base_dxgi, false),
                        hamlet_vk::targets::vk_target_format(req_fmt, false),
                    ) && hamlet_vk::targets::sampled_alias_compatible(base_vk, req_vk)
                    {
                        let slot = self.gpu.target_alias_index(crate::gpu::PendingTargetAliasKind::Volume(vd), req_fmt);
                        if slot != 0 {
                            return slot;
                        }
                    }
                }
                base_idx
            }
        }
    }

    /// Build a [`hamlet_vk::VolumeDesc`] for a 3D or 1D UAV volume texture `res` (`None` if
    /// ineligible or indices are exhausted).
    fn volume_desc(&self, res: *mut c_void, uav: bool) -> Option<hamlet_vk::VolumeDesc> {
        let rs = self.resource_state(res)?;
        let d = &rs.desc;
        let uav_res = d.flags & RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != 0 && d.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL == 0;
        // m6 p3j: a 1D texture written through a UAV (the lighting PS reads a 16-texel one)
        // gets a 1D image in the same pool; before, it read the default image.
        let one_d = d.dimension == RESOURCE_DIMENSION_TEXTURE1D && uav_res && d.depth_or_array_size <= 1 && d.height <= 1;
        let is_volume = (d.dimension == RESOURCE_DIMENSION_TEXTURE3D && uav_res) || one_d;
        if !is_volume || resource::mip_count(&d.base()) != 1 {
            if d.dimension == RESOURCE_DIMENSION_TEXTURE3D {
                self.texsrc.fallback(res as u64, "3d", Some(&d.base()));
            }
            return None;
        }
        let key = res as u64;
        // m6 p3j: one index for both arrays (UAV reads go through the sampled array).
        let (srv_index, storage_index) = if uav {
            let s = self.gpu.volume_storage_slot(key);
            (s, s)
        } else if uav_res {
            (self.gpu.uav_index(key), 0)
        } else {
            (self.gpu.texture_index(key), 0)
        };
        let index = srv_index.max(storage_index);
        if index == 0 {
            self.texsrc.fallback(key, "exhausted", Some(&d.base()));
            return None;
        }
        Some(hamlet_vk::VolumeDesc {
            key,
            width: d.width.min(u32::MAX as u64) as u32,
            height: d.height.max(1),
            depth: (d.depth_or_array_size as u32).max(1),
            dxgi_format: d.format | if one_d { hamlet_vk::textures::DXGI_1D_FLAG } else { 0 },
            srv_index,
            storage_index,
        })
    }

    /// Bindless index of a view of volume texture `res` (a 3D texture GPU work writes through
    /// a UAV; m6 p3g): its frontend sampled index, or with `uav` its storage slot. The
    /// presenter's 3D image is queued so it exists before the view is used. 0 (the default
    /// image) for anything that is not such a texture.
    fn volume_index(&self, res: *mut c_void, uav: bool) -> u32 {
        let Some(vd) = self.volume_desc(res, uav) else { return 0 };
        self.gpu.queue_volume(vd);
        vd.srv_index.max(vd.storage_index)
    }


    /// Frontend index of a sampled (non-UAV) 3D texture whose texels are `len` bytes at `ptr`
    /// (m6 p3j, [`crate::volsrc`]): a volume image without a storage slot, uploaded from that
    /// memory whenever its content changes. 0 (the white default) for shapes it cannot read.
    pub(crate) fn sampled_volume_index(&self, key: u64, desc: &ResourceDesc, ptr: u64, len: u64) -> u32 {
        let usable = crate::volsrc::texel_bytes(desc.format).is_some()
            && len > 0
            && len <= crate::volsrc::MAX_VOLUME_BYTES
            && (1..=hamlet_vk::volumes::MAX_VOLUME_EDGE as u64).contains(&desc.width)
            && (1..=hamlet_vk::volumes::MAX_VOLUME_EDGE).contains(&desc.height)
            && desc.sample_desc.count <= 1;
        if !usable {
            self.texsrc.fallback(key, "3d", Some(desc));
            return 0;
        }
        if !crate::volsrc::layout_supported(desc.layout, crate::volsrc::texel_bytes(desc.format).unwrap_or(0)) {
            // Watched for `HAMLET_DUMP_3D` only (no image): the layout is not readable yet.
            if std::env::var_os("HAMLET_DUMP_3D").is_some() {
                crate::volsrc::sources().track(key, ptr, len, desc);
            }
            self.texsrc.fallback(key, "3d-layout", Some(desc));
            return 0;
        }
        let index = self.gpu.texture_index(key);
        if index == 0 {
            self.texsrc.fallback(key, "exhausted", Some(desc));
            return 0;
        }
        self.gpu.queue_volume(hamlet_vk::VolumeDesc {
            key,
            width: desc.width as u32,
            height: desc.height,
            depth: (desc.depth_or_array_size as u32).max(1),
            dxgi_format: desc.format,
            srv_index: index,
            storage_index: 0,
        });
        crate::volsrc::sources().track(key, ptr, len, desc);
        index
    }
}

impl D3D12XRuntime {
    /// Storage slot for a texture UAV of `res` (its presenter image; 0 = default image).
    ///
    /// A UAV of a depth-stencil resource (m6 p3i: the deferred-lighting classification depth,
    /// `D16_UNORM_S8_UINT` + `ALLOW_UNORDERED_ACCESS`, written by a compute pass and then used
    /// for depth-equal tests) gets a colour storage image of the view's format keyed
    /// `res | DEPTH_STORAGE_TAG`; dispatches that bind it are bracketed with
    /// `SyncDepthStorage` copies (see [`depth_storage_uses`]). Before, it got slot 0 and the
    /// writes were lost, so every lighting tile failed its depth test.
    fn texture_uav_index(&self, res: *mut c_void, view_format: u32, mip: u32, plane_slice: u32) -> u32 {
        let Some(rs) = self.resource_state(res) else { return 0 };
        if rs.desc.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0 {
            let Some(depth) = self.target_desc(res, true) else { return 0 };
            let mip = mip.min(depth.mip_levels().saturating_sub(1));
            if is_stencil_storage_view(rs.desc.format, view_format, plane_slice) {
                let s = hamlet_vk::RenderTargetDesc {
                    key: res as u64 | hamlet_vk::STENCIL_STORAGE_TAG,
                    dxgi_format: 62, // R8_UINT
                    srv_index: 0,
                    is_depth: false,
                    ..depth
                };
                self.gpu.queue_target(depth);
                self.gpu.queue_target(s);
                note_depth_storage(res as u64);
                return if mip == 0 {
                    self.gpu.storage_index(s)
                } else {
                    let slot = self.gpu.target_mip_uav_index(s, mip as u16);
                    if slot != 0 { slot } else { self.gpu.storage_index(s) }
                };
            }
            let Some(format) = depth_storage_format(rs.desc.format, view_format) else {
                self.texsrc.fallback(res as u64, "depth-uav", Some(&rs.desc.base()));
                return 0;
            };
            let d = hamlet_vk::RenderTargetDesc {
                key: res as u64 | hamlet_vk::DEPTH_STORAGE_TAG,
                dxgi_format: format,
                srv_index: 0,
                is_depth: false,
                ..depth
            };
            self.gpu.queue_target(depth);
            self.gpu.queue_target(d);
            note_depth_storage(res as u64);
            return if mip == 0 {
                self.gpu.storage_index(d)
            } else {
                let slot = self.gpu.target_mip_uav_index(d, mip as u16);
                if slot != 0 { slot } else { self.gpu.storage_index(d) }
            };
        }
        match self.target_desc(res, false) {
            Some(d) => {
                // Raw-block BC encoder UAVs (`R32G32[B32A32]_UINT`) keep separate single-mip images
                // keyed `mip_key` so GPU BC block copies stay per-mip; all other multi-mip UAVs
                // share one real multi-mip `VkImage` with per-mip UAV `VkImageView`s (m6 p3m6).
                let raw_blocks = matches!(rs.desc.format, 3 | 17);
                let mip = mip.min(resource::mip_count(&rs.desc.base()).saturating_sub(1));
                if raw_blocks {
                    let d = self.mip_target_desc(d, mip);
                    if mip != 0 {
                        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if std::env::var_os("HAMLET_UAV_PROBE").is_some() && LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                            eprintln!("[hamlet-d3d12x] UAV of mip {mip}: res 0x{:x} -> image 0x{:x} {}x{} fmt {}", res as u64, d.key, d.width, d.height, d.dxgi_format);
                        }
                    }
                    self.gpu.queue_target(d);
                    self.gpu.storage_index(d)
                } else {
                    self.gpu.queue_target(d);
                    if mip == 0 {
                        self.gpu.storage_index(d)
                    } else {
                        let slot = self.gpu.target_mip_uav_index(d, mip as u16);
                        if slot != 0 { slot } else { self.gpu.storage_index(d) }
                    }
                }
            }
            None => self.volume_index(res, true),
        }
    }

    /// Presenter image of mip `mip` of the UAV texture `base` describes (`base` itself for mip
    /// 0): its own single-mip image keyed [`hamlet_vk::mip_key`], with its own UAV index.
    pub(crate) fn mip_target_desc(&self, base: hamlet_vk::RenderTargetDesc, mip: u32) -> hamlet_vk::RenderTargetDesc {
        if mip == 0 {
            return base;
        }
        let key = hamlet_vk::mip_key(base.key, mip);
        hamlet_vk::RenderTargetDesc {
            key,
            width: (base.width >> mip.min(31)).max(1),
            height: (base.height >> mip.min(31)).max(1),
            srv_index: self.gpu.uav_index(key),
            ..base
        }
    }

    /// Native buffer view of `[gpu_va + first * elem, ..)` (`D3D12_BUFFER_SRV/UAV` fields).
    ///
    /// * structured (`stride > 0`): `base | stride << 48`, `num` records;
    /// * raw, or a null desc: stride 0, the byte count as records;
    /// * typed (`format` set, no stride, not raw; m6 p3g): stride = the element size, `num`
    ///   records, and Hamlet's typed-buffer format word in dword 3, so an indexed
    ///   `buffer_load_format_*` reads element `index` in the view's format. Before, typed views
    ///   were written like raw ones (stride 0, no format) and every index read element 0 as a
    ///   raw dword.
    pub(crate) fn buffer_view(&self, gpu_va: u64, format: u32, first: u64, num: u32, stride: u32, raw: bool) -> [u64; 2] {
        self.buffer_view_ex(gpu_va, format, first, num, stride, raw, false)
    }

    pub(crate) fn buffer_view_ex(
        &self,
        gpu_va: u64,
        format: u32,
        first: u64,
        num: u32,
        stride: u32,
        raw: bool,
        is_uav: bool,
    ) -> [u64; 2] {
        let typed = if stride == 0 && !raw && format != 0 { crate::resource::typed_buffer_word_of(format) } else { None };
        note_buffer_view(format, stride, raw, typed.is_some());
        let elem = if stride > 0 {
            stride
        } else if raw {
            4
        } else if let Some(w) = typed {
            hamlet_spv::emit::typed_buffer_bytes(w).unwrap_or(4)
        } else {
            resource::format_block_info(format).0
        };
        let (stride_field, records) = match typed {
            Some(_) => (elem, num),
            None if stride == 0 => (0, num.saturating_mul(elem)),
            None => (stride, num),
        };
        let byte_len = (num as u64).saturating_mul(elem as u64);
        let (guest, records) = if gpu_va == 0 {
            (0, 0)
        } else {
            self.gpu.buffer_view_base_sized_ex(
                gpu_va.wrapping_add(first.wrapping_mul(elem as u64)),
                byte_len,
                records,
                is_uav,
            )
        };
        let mut slot = crate::gpu::buffer_slot(guest, stride_field, records);
        slot[1] |= (typed.unwrap_or(0) as u64) << 32;
        slot
    }

    /// Native slot of `CreateShaderResourceView` / `CreateUnorderedAccessView`. Both descs
    /// are 40 bytes; the buffer member sits at +16 in the SRV desc (after
    /// `Shader4ComponentMapping`) and at +8 in the UAV desc. A null desc views the whole
    /// resource (buffers as raw 32-bit words).
    unsafe fn view_slot(&self, res: *mut c_void, desc: *const u32, uav: bool) -> [u64; 2] {
        let bytes = if desc.is_null() { None } else { crate::sys::try_read(desc as usize, 40) };
        let u = |o: usize| bytes.as_ref().map(|b| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
        let view_dim = u(4).unwrap_or(0);
        // `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE = 11`: pResource is NULL and
        // the acceleration structure's GPU VA lives at `desc + 16`. All 13 RT shaders load the
        // 64-bit guest VA from dword 0..1 of the 16-byte SRV slot.
        if !uav && view_dim == 11 {
            let loc = bytes.as_ref().map_or(0, |b| u64::from_le_bytes(b[16..24].try_into().unwrap()));
            let guest = if loc != 0 { self.gpu.guest_va_high_ok(loc, "as_srv").unwrap_or(0) } else { 0 };
            return [guest, 0];
        }
        let Some(rs) = self.resource_state(res) else { return [0, 0] };
        let is_buffer = rs.desc.dimension == RESOURCE_DIMENSION_BUFFER || (bytes.is_some() && view_dim == 1);
        if !is_buffer {
            // SRV desc: Format +0, ViewDimension +4, Texture2D(Array) fields from +16.
            let view = bytes.as_ref().and_then(|b| crate::texsrc::SrvView::parse(b));
            // A texture UAV's dword 0 is its storage-image index (bindings 9 / 13).
            let view_format = bytes.as_ref().map_or(0, |b| u32::from_le_bytes(b[0..4].try_into().unwrap()));
            // UAV desc: Texture2D { MipSlice +8, PlaneSlice +12 },
            // Texture2DArray { MipSlice +8, FirstArraySlice +12, ArraySize +16, PlaneSlice +20 },
            // Texture3D { MipSlice +8, FirstWSlice +12, WSize +16 }.
            let mip_slice = if uav && matches!(view_dim, 2..=5 | 8) { u(8).unwrap_or(0) } else { 0 };
            let plane_slice = if uav {
                match view_dim {
                    4 => u(12).unwrap_or(0),
                    5 => u(20).unwrap_or(0),
                    _ => 0,
                }
            } else {
                0
            };
            let base_desc = rs.desc.base();
            let (idx, base_mip, view_mips) = if uav {
                (self.texture_uav_index(res, view_format, mip_slice, plane_slice), mip_slice, 1)
            } else {
                let (bm, vm) = view.map_or((0, u32::MAX), |v| (v.most_detailed, v.mip_levels));
                (self.texture_view_index(res, view), bm, vm)
            };
            return texture_slot(idx, &base_desc, view_dim, base_mip, view_mips, uav);
        }
        let b = if uav { 8 } else { 16 };
        let format = u(0).unwrap_or(0);
        let first = bytes.as_ref().map(|x| u64::from_le_bytes(x[b..b + 8].try_into().unwrap())).unwrap_or(0);
        let num = u(b + 8).unwrap_or((rs.size / 4).min(u32::MAX as u64) as u32);
        let stride = u(b + 12).unwrap_or(0);
        // `Flags` is at +32 in both (SRV: after the stride; UAV: after the counter offset).
        let flags = u(32).unwrap_or(1);
        self.buffer_view_ex(rs.gpu_va, format, first, num, stride, flags & 1 != 0, uav)
    }

    fn view_record(&self, tag: u32, resource: *mut c_void, desc_format: *const u32) -> DescriptorRecord {
        let rs = self.resource_state(resource);
        let format = if desc_format.is_null() {
            rs.map(|r| r.desc.format).unwrap_or(0)
        } else {
            unsafe { *desc_format }
        };
        // RTV / DSV array slice (prep H §2.2 step 8): RTV `{Format, ViewDimension, union @8}`
        // (TEXTURE2DARRAY 5: FirstArraySlice @12; TEXTURE2DMSARRAY 7: @8); DSV `{Format,
        // ViewDimension, Flags @8, union @12}` (TEXTURE2DARRAY 4: @16; TEXTURE2DMSARRAY 6: @12).
        let (mut first_slice, mut dsv_flags) = (0, 0);
        if !desc_format.is_null() && (tag == DESC_TAG_RTV || tag == DESC_TAG_DSV) {
            if let Some(b) = crate::sys::try_read(desc_format as usize, 24) {
                let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                if tag == DESC_TAG_RTV {
                    first_slice = match u(4) {
                        5 => u(12),
                        7 => u(8),
                        _ => 0,
                    };
                } else {
                    dsv_flags = u(8);
                    first_slice = match u(4) {
                        4 => u(16),
                        6 => u(12),
                        _ => 0,
                    };
                }
            }
        }
        DescriptorRecord {
            tag,
            format,
            gpu_va: rs.map(|r| r.gpu_va).unwrap_or(0),
            size: rs.map(|r| r.size).unwrap_or(0),
            resource: resource as u64,
            first_slice,
            dsv_flags,
        }
    }
}

/// RDNA2 / GFX10.3 `SQ_RSRC_IMG_*` resource type (`WORD3[31:28]`).
fn rdna_image_type(desc: &ResourceDesc, view_dim: u32, uav: bool) -> u32 {
    let msaa = desc.sample_desc.count > 1;
    let from_view = if uav {
        match view_dim {
            2 => Some(8),  // 1D
            3 => Some(12), // 1D_ARRAY
            4 => Some(9),  // 2D
            5 => Some(13), // 2D_ARRAY
            8 => Some(10), // 3D
            _ => None,
        }
    } else {
        match view_dim {
            2 => Some(8),       // 1D
            3 => Some(12),      // 1D_ARRAY
            4 => Some(9),       // 2D
            5 => Some(13),      // 2D_ARRAY
            6 => Some(14),      // 2D_MSAA
            7 => Some(15),      // 2D_MSAA_ARRAY
            8 => Some(10),      // 3D
            9 | 10 => Some(11), // CUBE / CUBE_ARRAY
            _ => None,
        }
    };
    from_view.unwrap_or_else(|| match desc.dimension {
        RESOURCE_DIMENSION_TEXTURE1D => {
            if desc.depth_or_array_size > 1 { 12 } else { 8 }
        }
        RESOURCE_DIMENSION_TEXTURE3D => 10,
        _ if msaa => {
            if desc.depth_or_array_size > 1 { 15 } else { 14 }
        }
        _ => {
            if desc.depth_or_array_size > 1 { 13 } else { 9 }
        }
    })
}

/// Encode a 128-bit native texture SRV/UAV slot (`SQ_IMG_RSRC_WORD0..3`).
///
/// * `dw0` (`q0[31:0]`): Hamlet bindless image index (`MIMG` reads only this dword).
/// * `dw1` (`q0[63:32]`): RDNA2 `WIDTH_LO` in `[31:30]` (`(width - 1) & 3`) plus a non-zero
///   format bit (`1 << 20`) so DXC `GetDimensions()` null-T# checks (`dw1 == 0`) see a valid view.
/// * `dw2` (`q1[31:0]`): RDNA2 `WIDTH_HI` in `[13:0]` (`(width - 1) >> 2`) and `HEIGHT` in
///   `[29:14]` (`height - 1`).
/// * `dw3` (`q1[63:32]`): identity swizzle (`0xFAC` in `[11:0]`), `BASE_LEVEL` in `[15:12]`,
///   `LAST_LEVEL` (or `log2(samples)` for MSAA) in `[19:16]`, and `SQ_RSRC_IMG_*` in `[31:28]`.
pub fn texture_slot(index: u32, desc: &ResourceDesc, view_dim: u32, base_mip: u32, view_mips: u32, uav: bool) -> [u64; 2] {
    if desc.width == 0 {
        return [index as u64, 0];
    }
    let w = (desc.width.clamp(1, 65536) as u32) - 1;
    let h = desc.height.clamp(1, 65536) - 1;
    let total_mips = resource::mip_count(desc).max(1);
    let base = base_mip.min(total_mips - 1);
    let mips = if uav {
        1
    } else if view_mips == 0 || view_mips == u32::MAX {
        total_mips - base
    } else {
        view_mips.min(total_mips - base).max(1)
    };
    let msaa = desc.sample_desc.count > 1;
    let base_level = if msaa { 0 } else { base.min(15) };
    let last_level = if msaa { desc.sample_desc.count.trailing_zeros().min(4) } else { (base + mips - 1).min(15) };
    let rsrc_type = rdna_image_type(desc, view_dim, uav);
    let dw0 = index;
    let dw1 = (1u32 << 20) | ((w & 0x3) << 30);
    let dw2 = ((w >> 2) & 0x3FFF) | ((h & 0xFFFF) << 14);
    let dw3 = 0xFAC | (base_level << 12) | (last_level << 16) | ((rsrc_type & 0xF) << 28);
    [(dw0 as u64) | ((dw1 as u64) << 32), (dw2 as u64) | ((dw3 as u64) << 32)]
}

/// `true` when a UAV of depth-stencil format `depth` views its 8-bit stencil plane.
pub fn is_stencil_storage_view(depth: u32, view: u32, plane_slice: u32) -> bool {
    matches!(depth, 19 | 20 | 44 | 45 | 118) && (plane_slice == 1 || matches!(view, 22 | 47 | 60..=64 | 120))
}

/// Colour format of the storage stand-in for a UAV of depth format `depth` viewed as `view`
/// (m6 p3i): the view's own single-channel format when its texel size matches the depth
/// aspect, `R16_UINT` / `R32_FLOAT` for an unknown view format; `None` otherwise.
pub fn depth_storage_format(depth: u32, view: u32) -> Option<u32> {
    // DXGI: D16_UNORM 55, Xbox D16_UNORM_S8_UINT 118; D32_FLOAT 40, D32_FLOAT_S8X24_UINT 20,
    // R32_TYPELESS 39 / R16_TYPELESS 53 (typeless depth resources).
    let bits = match depth {
        55 | 118 | 53 => 16,
        40 | 20 | 39 | 19 => 32,
        _ => return None,
    };
    match (bits, view) {
        (16, 0) => Some(57),
        (32, 0) => Some(41),
        (16, 54 | 56 | 57 | 58 | 59) => Some(view),
        (32, 41..=43) => Some(view),
        _ => None,
    }
}

/// Depth resources whose UAVs have a storage stand-in (m6 p3i).
static DEPTH_STORAGE: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
static DEPTH_STORAGE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn note_depth_storage(key: u64) {
    if let Ok(mut s) = DEPTH_STORAGE.lock()
        && s.insert(key)
    {
        DEPTH_STORAGE_ANY.store(true, Ordering::Relaxed);
        let n = s.len();
        if n <= 16 {
            eprintln!("[hamlet-d3d12x] depth UAV stand-in for resource 0x{key:x} ({n} in all)");
        } else if n == 17 {
            eprintln!("[hamlet-d3d12x] further depth UAV stand-in logs suppressed (materialized lazily on SyncDepthStorage)");
        }
    }
}

/// Remove a destroyed depth resource from the depth-UAV stand-in set so a later resource
/// reusing the same pointer does not falsely trigger `SyncDepthStorage`.
pub(crate) fn forget_depth_storage(key: u64) {
    if !DEPTH_STORAGE_ANY.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(mut s) = DEPTH_STORAGE.lock() {
        s.remove(&key);
        if s.is_empty() {
            DEPTH_STORAGE_ANY.store(false, Ordering::Relaxed);
        }
    }
}

/// `true` when `key` is a depth resource with a UAV stand-in.
pub fn is_depth_storage(key: u64) -> bool {
    DEPTH_STORAGE_ANY.load(Ordering::Relaxed) && DEPTH_STORAGE.lock().is_ok_and(|s| s.contains(&key))
}

pub fn any_depth_storage() -> bool {
    DEPTH_STORAGE_ANY.load(Ordering::Relaxed)
}

/// Buffer views created so far by `(DXGI format, structure stride, raw, typed)` (m6 p3g: which
/// typed-buffer formats the title uses).
static BUFFER_VIEW_CENSUS: std::sync::Mutex<std::collections::BTreeMap<(u32, u32, bool, bool), u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn note_buffer_view(format: u32, stride: u32, raw: bool, typed: bool) {
    if let Ok(mut m) = BUFFER_VIEW_CENSUS.lock() {
        *m.entry((format, stride, raw, typed)).or_default() += 1;
    }
}

/// `"fmt=42 stride=0 typed: 1234"` lines, most frequent first.
pub fn buffer_view_census() -> Vec<String> {
    let Ok(m) = BUFFER_VIEW_CENSUS.lock() else { return Vec::new() };
    let mut v: Vec<_> = m.iter().map(|(k, n)| (*k, *n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v.into_iter()
        .map(|((format, stride, raw, typed), n)| {
            let kind = if typed { "typed" } else if raw { "raw" } else if stride > 0 { "structured" } else { "untyped" };
            format!("fmt={format} stride={stride} {kind}: {n}")
        })
        .collect()
}

/// `D3D12_SRV_DIMENSION_TEXTURE2D`.
pub const SRV_DIMENSION_TEXTURE2D: u32 = 4;

/// The sampled-texture record of a 2D or 2D-array view of `desc` whose memory starts at host
/// `ptr` (`len` bytes): every mip from `MostDetailedMip` and every slice of the view, in
/// Hamlet's linear footprint (rows `align(row, 256)` apart, subresources 512-aligned) or, for
/// `XG_TEXTURE_LAYOUT` `0x10A` / `0x109`, in GFX10 64 KiB tiles at Hamlet's tile placement.
/// `Err` names why the presenter cannot upload it (see [`crate::texsrc::plan_texture`]).
pub fn sampled_texture(
    key: u64,
    resource: Option<u64>,
    desc: &ResourceDesc,
    view: Option<crate::texsrc::SrvView>,
    ptr: u64,
    len: u64,
) -> Result<crate::gpu::SampledTexture, &'static str> {
    if ptr == 0 {
        return Err("no-memory");
    }
    let detile = crate::texsrc::detile_enabled();
    let p = crate::texsrc::plan_texture_cached(desc, view, len, detile)?;
    Ok(crate::gpu::SampledTexture {
        key,
        index: 0,
        resource,
        ptr,
        pages: false,
        width: p.width,
        height: p.height,
        mips: p.mips,
        layers: p.layers,
        dxgi_format: p.format,
        one_d: p.one_d,
        last_touch: 0,
        row_pitch: p.first_row_pitch,
        bytes: p.span,
        plan: std::sync::Arc::clone(&p.plan),
        shape_sig: crate::texsrc::shape_sig(desc, view, detile),
        label: crate::services::desc_text(desc).into(),
        uploaded_hash: None,
        uploads: 0,
        failed: false,
        skip: 0,
        unchanged: 0,
        unreadable_streak: 0,
        dirty: false,
        gpu_owned: false,
        dynamic: false,
        unloaded: false,
        had_frontend_image: false,
    })
}

// ---------------------------------------------------------------------------------------------
// Slot implementations (slot number in the comment)
// ---------------------------------------------------------------------------------------------

/// 7
unsafe extern "system" fn dev_get_node_count(this: *mut c_void) -> u32 {
    unsafe { rec(this, "GetNodeCount") };
    1
}

unsafe fn make_queue(this: *mut c_void, desc: *const CommandQueueDesc, ppv: *mut *mut c_void) -> HResult {
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let st = QueueState { desc: unsafe { *desc }, executed_lists: AtomicU64::new(0) };
    let q = rt.new_proxy(iface::COMMAND_QUEUE, "ID3D12CommandQueue", cmd::QUEUE_VTBL.as_ptr(), this, ProxyState::Queue(st));
    if crate::cmd::wait64_trace_enabled() {
        let d = unsafe { *desc };
        eprintln!(
            "[hamlet-wait64] CREATE_QUEUE q=0x{:x} type={} prio={} flags={:#x} node={:#x}",
            q as usize, d.list_type, d.priority, d.flags, d.node_mask,
        );
    }
    unsafe { hand_out(q, ppv) }
}

/// 8
unsafe extern "system" fn dev_create_command_queue(
    this: *mut c_void,
    desc: *const CommandQueueDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommandQueue");
        make_queue(this, desc, ppv)
    }
}

/// 75 `CreateCommandQueue1(desc, CreatorID, riid, ppv)`
unsafe extern "system" fn dev_create_command_queue1(
    this: *mut c_void,
    desc: *const CommandQueueDesc,
    _creator: *const Guid,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommandQueue1");
        make_queue(this, desc, ppv)
    }
}

/// 9
unsafe extern "system" fn dev_create_command_allocator(
    this: *mut c_void,
    list_type: u32,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateCommandAllocator") };
    let rt = unsafe { rt(this) };
    let a = rt.new_proxy(
        iface::COMMAND_ALLOCATOR,
        "ID3D12CommandAllocator",
        cmd::ALLOCATOR_VTBL.as_ptr(),
        this,
        ProxyState::Allocator { list_type },
    );
    unsafe { hand_out(a, ppv) }
}

/// Native program of a classic `D3D12_GRAPHICS_PIPELINE_STATE_DESC`: FSSM VS + optional PS
/// inside the DXBC containers; `BlendState` @120, `SampleMask` @448, `RasterizerState` @452,
/// `DepthStencilState` @496. Allows VS-only classic PSOs (m6 p3m14a Z13).
unsafe fn classic_graphics_native(desc: *const GraphicsPipelineStateDescPrefix) -> Option<crate::gpu::NativeProgram> {
    let d = unsafe { &*desc };
    let read = |bc: &ShaderBytecode| {
        (proxy::plausible_ptr(bc.p_shader_bytecode) && bc.bytecode_length > 0 && bc.bytecode_length <= pso::MAX_SHADER_BYTES)
            .then(|| unsafe { std::slice::from_raw_parts(bc.p_shader_bytecode, bc.bytecode_length) }.to_vec())
    };
    let vc = read(&d.vs)?;
    let vs = pso::native_stage_from_dxbc(&vc, true)?;
    let (ps, ps_host) = match read(&d.ps) {
        Some(pc) => {
            let ps = pso::native_stage_from_dxbc(&pc, false)?;
            let h = pso::code_host_in(d.ps.p_shader_bytecode as u64, &pc, &ps);
            (ps, h)
        }
        None => (Vec::new(), 0),
    };
    // m6 p3j: INPUT_LAYOUT at +552 (pointer) / +560 (count) of the x64 desc.
    let layout = crate::sys::try_read(desc as usize + 552, 12).and_then(|b| {
        let ptr = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        unsafe { crate::fetch::read_input_layout(ptr as *const u8, u32::from_le_bytes(b[8..12].try_into().unwrap())) }
    });
    let vs = crate::fetch::resolve_vs(vs, &vc, layout.as_deref());
    let vs_host = pso::code_host_in(d.vs.p_shader_bytecode as u64, &vc, &vs);
    let mut state = pso::d3d12_default_state();
    let mut bias = None;
    let mut sample_mask = u32::MAX;
    if let Some(b) = crate::sys::try_read(desc as usize, 548) {
        crate::gpu::apply_blend_desc(&mut state, &b[120..448]);
        sample_mask = u32::from_le_bytes(b[448..452].try_into().unwrap());
        crate::gpu::apply_rasterizer(&mut state, &b[452..496]);
        crate::gpu::apply_depth_stencil(&mut state, &b[496..548]);
        bias = crate::gpu::rasterizer_depth_bias(&b[452..496]);
        crate::hwstate::note(|| format!("classic {}", crate::hwstate::rasterizer_key(&b[452..496]).unwrap_or_default()));
    }
    Some(
        crate::gpu::NativeProgram::new(vs, ps, state)
            .with_code_hosts(vs_host, ps_host)
            .with_desc_bias(bias)
            .with_sample_mask(sample_mask),
    )
}

/// Apply `D3D12XBOX_DERIVED_GRAPHICS_STATE_DESC` overrides (`u32 type` + union @4; type 0
/// depth-stencil, 1 rasterizer, 2 blend, 3 sample mask) on top of the source program: its
/// fixed-function state and, for a rasterizer desc, the depth bias the PSO binds (m6 p3m12).
/// Every depth-stencil / rasterizer desc is counted in the state census ([`crate::hwstate`]).
unsafe fn apply_derived_overrides(n_prog: &mut crate::gpu::NativeProgram, n: u32, descs: *const u8, stride: usize) {
    if !proxy::plausible_ptr(descs) {
        return;
    }
    for i in 0..n.min(16) as usize {
        let Some(b) = crate::sys::try_read(descs as usize + i * stride, stride) else { return };
        apply_derived_override(n_prog, &b);
    }
}

/// Decoded payload of derived graphics state desc type 5 (`D3D12XBOX_DEPTH_STENCIL_OPTIONS_DESC`,
/// 22 active bytes `body[0x00..0x16]`; bytes `+0x16..` are uninitialized stack/union tail).
///
/// Proven from all 16 distinct type-5 dumps (`m6p3m14a/g1.log`) and `pipelines.bin`:
/// - `+0x00..+0x0F`: four `u32` option words (all `0` in all 112 observed descs).
/// - `+0x10`: `back_stencil_read_mask` (`0x28`/`0xff` on color PSOs `#1..#12`; `0xd3` on
///   light-volume stencil PSOs `bb2747242d8e0960` / `808547556308c9b3` `#13..#16`, matching
///   `pipelines.bin`'s only `0xd3` entries).
/// - `+0x11`: `back_stencil_write_mask` (`0x00` on color PSOs `#1..#12`; `0x10`/`0x80`/`0x90` on
///   light-volume stencil PSOs `#13..#16`).
/// - `+0x12..+0x15`: four `u8` option bytes (all `0` in all 112 observed descs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DerivedType5 {
    pub flags_words: [u32; 4],
    pub back_stencil_read_mask: u8,
    pub back_stencil_write_mask: u8,
    pub tail_bytes: [u8; 4],
}

impl DerivedType5 {
    /// Minimum active payload size of type 5 inside the derived-desc union (`+0x00..+0x16`).
    pub const MIN_BYTES: usize = 0x16;

    /// Whether this type-5 desc enables dynamic depth-bounds testing (`bb2747242d8e0960` and
    /// `808547556308c9b3` stencil-volume PSOs carry non-zero `back_stencil_write_mask`
    /// `0x10`/`0x80`/`0x90`, while color PSOs `#1..#12` carry `0x00`).
    pub fn enables_depth_bounds(&self) -> bool {
        self.back_stencil_write_mask != 0 || self.flags_words[0] == 1
    }
}

/// Parse derived graphics state desc type 5 (`body` = bytes after the 4-byte type tag).
pub(crate) fn parse_derived_type5(body: &[u8]) -> Option<DerivedType5> {
    if body.len() < DerivedType5::MIN_BYTES {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes(body[o..o + 4].try_into().unwrap());
    Some(DerivedType5 {
        flags_words: [u(0x00), u(0x04), u(0x08), u(0x0C)],
        back_stencil_read_mask: body[0x10],
        back_stencil_write_mask: body[0x11],
        tail_bytes: [body[0x12], body[0x13], body[0x14], body[0x15]],
    })
}

/// One derived desc (`u32 type`, then the D3D12 desc).
pub(crate) fn apply_derived_override(prog: &mut crate::gpu::NativeProgram, b: &[u8]) {
    let Some(ty) = b.get(0..4).map(|w| u32::from_le_bytes(w.try_into().unwrap())) else { return };
    let body = &b[4..];
    match ty {
        0 => {
            // The union member is the 52-byte `D3D12_DEPTH_STENCIL_DESC`: there is no
            // `DepthBoundsTestEnable`. Measured (m6 p3m12 run d1, 35,000 descs): the dword at
            // offset 52 is 0 in most descs and an arbitrary value (`0xb76c6d00`, `0xa6f1a862`,
            // `0x614`, ...) in about 4,400, i.e. memory the title never set.
            let ds = &body[..body.len().min(52)];
            crate::gpu::apply_depth_stencil(&mut prog.state, ds);
            crate::hwstate::note(|| {
                let u = |o: usize| ds.get(o..o + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()));
                format!("derived depth-stencil-desc depth={} write={} func={} stencil={}", u(0), u(4), u(8), u(12))
            });
        }
        1 => {
            crate::gpu::apply_rasterizer(&mut prog.state, body);
            if body.len() >= 24 {
                prog.desc_bias = crate::gpu::rasterizer_depth_bias(body);
            }
            crate::hwstate::note(|| format!("derived {}", crate::hwstate::rasterizer_key(body).unwrap_or_default()));
        }
        2 => {
            crate::gpu::apply_blend_desc(&mut prog.state, body);
            if let Some(sm) = prog.cb_shader_mask {
                prog.state.blend.write_mask &= (sm & 0xF) as u8;
                for (i, b) in prog.state.mrt_blend.iter_mut().enumerate() {
                    b.write_mask &= ((sm >> (4 * (i + 1))) & 0xF) as u8;
                }
            }
        }
        3 => {
            let sm = body.get(0..4).map_or(u32::MAX, |w| u32::from_le_bytes(w.try_into().unwrap()));
            prog.sample_mask = sm;
            crate::hwstate::note(|| format!("derived sample-mask {sm:#x}"));
        }
        5 => {
            prog.has_derived_type5 = true;
            if let Some(t5) = parse_derived_type5(body) {
                let db = t5.enables_depth_bounds();
                if db {
                    prog.state.depth_bounds = true;
                }
                crate::hwstate::note(|| {
                    format!(
                        "derived type-5 back_stencil={:#04x}/{:#04x} depth_bounds={} flags={:x?}",
                        t5.back_stencil_read_mask, t5.back_stencil_write_mask, db, t5.flags_words
                    )
                });
                if t5.flags_words != [0; 4] || t5.tail_bytes != [0; 4] {
                    static NONZERO_OPT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if crate::hwstate::first(&NONZERO_OPT, 8) {
                        eprintln!(
                            "[hamlet-d3d12x] derived-type5 nonzero-opt vs={:016x} ps={:016x} flags={:x?} back={:#04x}/{:#04x} tail={:x?}",
                            prog.vs_hash, prog.ps_hash, t5.flags_words, t5.back_stencil_read_mask, t5.back_stencil_write_mask, t5.tail_bytes
                        );
                    }
                }
            }
        }
        other => crate::hwstate::note(|| {
            let dw: Vec<String> = body.chunks_exact(4).take(4).map(|w| format!("{:#x}", u32::from_le_bytes(w.try_into().unwrap()))).collect();
            format!("derived unknown-type {other} first dwords [{}]", dw.join(", "))
        }),
    }
}

/// 10
unsafe extern "system" fn dev_create_graphics_pipeline_state(
    this: *mut c_void,
    desc: *const GraphicsPipelineStateDescPrefix,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateGraphicsPipelineState") };
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { &*desc };
    let stages = unsafe { pso::capture_graphics_desc(rt, d) };
    let native = unsafe { classic_graphics_native(desc) };
    let p = rt.new_pso_proxy(
        this,
        PsoState::new("Graphics", stages.clone(), d.p_root_signature as usize).with_native(native),
    );
    if let Some(t) = trace::on() {
        t.pso_plain(p as usize, "CreateGraphicsPipelineState", d.p_root_signature as usize, &stages);
    }
    unsafe { hand_out(p, ppv) }
}

/// 11
unsafe extern "system" fn dev_create_compute_pipeline_state(
    this: *mut c_void,
    desc: *const ComputePipelineStateDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    if desc.is_null() {
        unsafe {
            rec(this, "CreateComputePipelineState");
            null_out(ppv);
        }
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let p = rt.create_compute_pso_for_device(this, unsafe { &*desc });
    unsafe { hand_out(p, ppv) }
}

/// 12
unsafe extern "system" fn dev_create_command_list(
    this: *mut c_void,
    _node_mask: u32,
    list_type: u32,
    _alloc: *mut c_void,
    initial_pso: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateCommandList") };
    let rt = unsafe { rt(this) };
    let l = rt.new_proxy(
        iface::COMMAND_LIST,
        "ID3D12GraphicsCommandList",
        cmd::COMMAND_LIST_VTBL.as_ptr(),
        this,
        ProxyState::CommandList(CommandListState::new(list_type, initial_pso, true)),
    );
    unsafe { hand_out(l, ppv) }
}

/// 51 `CreateCommandList1(nodeMask, type, flags, riid, ppv)` — created closed.
unsafe extern "system" fn dev_create_command_list1(
    this: *mut c_void,
    _node_mask: u32,
    list_type: u32,
    _flags: u32,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateCommandList1") };
    let rt = unsafe { rt(this) };
    let l = rt.new_proxy(
        iface::COMMAND_LIST,
        "ID3D12GraphicsCommandList",
        cmd::COMMAND_LIST_VTBL.as_ptr(),
        this,
        ProxyState::CommandList(CommandListState::new(list_type, std::ptr::null_mut(), false)),
    );
    unsafe { hand_out(l, ppv) }
}

pub const FEATURE_D3D12_OPTIONS: u32 = 0;
pub const FEATURE_FEATURE_LEVELS: u32 = 2;
pub const FEATURE_D3D12_OPTIONS5: u32 = 27;
pub const MAX_FEATURE_LEVEL: u32 = 0xc200; // D3D_FEATURE_LEVEL_12_2
pub const RAYTRACING_TIER_1_1: u32 = 11;

/// 13 — logs the feature enum; fills the few outputs a startup path depends on.
unsafe extern "system" fn dev_check_feature_support(this: *mut c_void, feature: u32, data: *mut c_void, size: u32) -> HResult {
    unsafe {
        rec(this, "CheckFeatureSupport");
        rec(this, &format!("CheckFeatureSupport(feature={feature})"));
    }
    if data.is_null() {
        return E_INVALIDARG;
    }
    match feature {
        FEATURE_FEATURE_LEVELS if size >= 24 => unsafe {
            let n = *(data as *const u32);
            let req = *(data.byte_add(8) as *const *const u32);
            let mut best = 0u32;
            if !req.is_null() {
                for i in 0..n.min(64) as usize {
                    let fl = *req.add(i);
                    if fl <= MAX_FEATURE_LEVEL && fl > best {
                        best = fl;
                    }
                }
            }
            *(data.byte_add(16) as *mut u32) = if best == 0 { MAX_FEATURE_LEVEL } else { best };
        },
        FEATURE_D3D12_OPTIONS5 if size >= 12 => unsafe {
            *(data.byte_add(8) as *mut u32) = RAYTRACING_TIER_1_1;
        },
        _ => {}
    }
    S_OK
}

/// 14
unsafe extern "system" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const DescriptorHeapDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateDescriptorHeap") };
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    match unsafe { rt(this) }.create_descriptor_heap_proxy(this, unsafe { *desc }) {
        Ok(h) => unsafe { hand_out(h, ppv) },
        Err(hr) => {
            unsafe { null_out(ppv) };
            hr
        }
    }
}

/// 15
unsafe extern "system" fn dev_get_descriptor_handle_increment_size(this: *mut c_void, heap_type: u32) -> u32 {
    unsafe { rec(this, "GetDescriptorHandleIncrementSize") };
    resource::descriptor_increment(heap_type)
}

/// 16
unsafe extern "system" fn dev_create_root_signature(
    this: *mut c_void,
    _node_mask: u32,
    blob: *const c_void,
    len: usize,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateRootSignature") };
    let bytes = if blob.is_null() || len == 0 || len > (1 << 20) {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(blob as *const u8, len) }.to_vec()
    };
    let layout = crate::gpu::parse_root_blob(&bytes);
    let r = unsafe { rt(this) }.new_child_proxy(this, "ID3D12RootSignature", ProxyState::RootSignature { bytes, layout });
    if let Some(t) = trace::on() {
        t.rootsig_created(r as usize, blob as usize, len);
    }
    unsafe { hand_out(r, ppv) }
}

/// 17
unsafe extern "system" fn dev_create_constant_buffer_view(this: *mut c_void, desc: *const ConstantBufferViewDesc, dest: u64) {
    unsafe { rec(this, "CreateConstantBufferView") };
    let (va, size) = if desc.is_null() { (0, 0) } else { unsafe { ((*desc).buffer_location, (*desc).size_in_bytes as u64) } };
    if let Some(t) = trace::on() {
        t.constant_buffer_view(dest, va, size);
    }
    let rt = unsafe { rt(this) };
    let native = rt.gpu.cbv_slot_checked(va, size);
    rt.write_view_slot(dest, native, va, DESC_TAG_CBV);
}

/// 18 — native slot: buffer view (`base | stride << 48`, records in dword 2) or the
/// bindless image index in dword 0 (section 7.4).
unsafe extern "system" fn dev_create_shader_resource_view(this: *mut c_void, res: *mut c_void, desc: *const u32, dest: u64) {
    unsafe { rec(this, "CreateShaderResourceView") };
    let rt = unsafe { rt(this) };
    if let Some(t) = trace::on() {
        t.view(dest, "srv", res as usize, desc as usize, VIEW_DESC_BYTES);
    }
    let native = unsafe { rt.view_slot(res, desc, false) };
    if crate::bvh::bvh_trace_enabled() && !desc.is_null() {
        if let Some(b) = crate::sys::try_read(desc as usize, VIEW_DESC_BYTES) {
            if u32::from_le_bytes(b[4..8].try_into().unwrap()) == 11 {
                crate::bvh::trace_as_srv(rt, "CreateShaderResourceView", res, &b, dest, native);
            }
        }
    }
    rt.write_view_slot(dest, native, res as u64, DESC_TAG_SRV);
}

/// 19
unsafe extern "system" fn dev_create_unordered_access_view(
    this: *mut c_void,
    res: *mut c_void,
    counter: *mut c_void,
    desc: *const u32,
    dest: u64,
) {
    unsafe { rec(this, "CreateUnorderedAccessView") };
    let rt = unsafe { rt(this) };
    if let Some(t) = trace::on() {
        t.view(dest, "uav", res as usize, desc as usize, VIEW_DESC_BYTES);
    }
    if !counter.is_null()
        && let Some(cs) = rt.resource_state(counter)
        && cs.gpu_va != 0
    {
        rt.gpu.note_gpu_writable_range(cs.gpu_va, cs.size.max(1));
    }
    let native = unsafe { rt.view_slot(res, desc, true) };
    rt.write_view_slot(dest, native, res as u64, DESC_TAG_UAV);
}

/// 20
unsafe extern "system" fn dev_create_render_target_view(this: *mut c_void, res: *mut c_void, desc: *const u32, dest: u64) {
    unsafe { rec(this, "CreateRenderTargetView") };
    let rt = unsafe { rt(this) };
    if let Some(t) = trace::on() {
        t.view(dest, "rtv", res as usize, desc as usize, VIEW_DESC_BYTES);
    }
    rt.write_descriptor(dest, DESCRIPTOR_HEAP_TYPE_RTV, rt.view_record(DESC_TAG_RTV, res, desc));
}

/// 21
unsafe extern "system" fn dev_create_depth_stencil_view(this: *mut c_void, res: *mut c_void, desc: *const u32, dest: u64) {
    unsafe { rec(this, "CreateDepthStencilView") };
    let rt = unsafe { rt(this) };
    if let Some(t) = trace::on() {
        t.view(dest, "dsv", res as usize, desc as usize, VIEW_DESC_BYTES);
    }
    rt.write_descriptor(dest, DESCRIPTOR_HEAP_TYPE_DSV, rt.view_record(DESC_TAG_DSV, res, desc));
}

/// Largest public view desc (`D3D12_SHADER_RESOURCE_VIEW_DESC` / `_UNORDERED_ACCESS_VIEW_DESC`).
const VIEW_DESC_BYTES: usize = 40;
/// `sizeof(D3D12_SAMPLER_DESC2)`; `D3D12_SAMPLER_DESC` is its first 52 bytes.
const SAMPLER_DESC_BYTES: usize = 56;
/// `sizeof(D3D12XBOX_SAMPLER_DESC)`.
const SAMPLER_DESC_X_BYTES: usize = 108;

/// Presenter sampler index for a sampler desc whose first four dwords are `Filter,
/// AddressU, AddressV, AddressW` (`D3D12_SAMPLER_DESC` / `_DESC2`; the same prefix is
/// assumed for `D3D12XBOX_SAMPLER_DESC`, **inferred**). The presenter's fixed samplers:
/// 0 linear/clamp, 1 linear/wrap, 2 point/clamp, 3 point/wrap.
pub fn sampler_index(filter: u32, address_u: u32) -> u32 {
    // D3D12_FILTER: min linear 0x10, mag linear 0x04, mip linear 0x01, anisotropic 0x55.
    let linear = filter & 0x14 != 0 || filter & 0x40 != 0;
    // WRAP 1, MIRROR 2, MIRROR_ONCE 5 repeat; CLAMP 3 and BORDER 4 do not.
    let wrap = matches!(address_u, 1 | 2 | 5);
    (if linear { 0 } else { 2 }) + u32::from(wrap)
}

fn dword(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// `D3D12_SAMPLER_DESC` (52 bytes): `Filter +0, AddressU/V/W +4/+8/+12, MipLODBias +16,
/// MaxAnisotropy +20, ComparisonFunc +24, BorderColor[4] +28, MinLOD +44, MaxLOD +48`.
/// `D3D12_FILTER` bits: mip linear 0x1, mag linear 0x4, min linear 0x10, anisotropic 0x40,
/// reduction `(f >> 7) & 3` (0 standard, 1 comparison, 2 minimum, 3 maximum).
pub fn decode_sampler_desc(b: &[u8]) -> Option<hamlet_vk::SamplerDesc> {
    if b.len() < 52 {
        return None;
    }
    let filter = dword(b, 0);
    let aniso = filter & 0x40 != 0;
    let addr = |o| dword(b, o).clamp(1, 5) as u8;
    Some(hamlet_vk::SamplerDesc {
        mag_linear: aniso || filter & 0x4 != 0,
        min_linear: aniso || filter & 0x10 != 0,
        mip: if aniso || filter & 0x1 != 0 { 2 } else { 1 },
        anisotropy: if aniso { dword(b, 20).clamp(1, 16) as u8 } else { 0 },
        reduction: match (filter >> 7) & 3 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        address: [addr(4), addr(8), addr(12)],
        min_lod_bits: dword(b, 44),
        max_lod_bits: dword(b, 48),
        mip_bias_bits: dword(b, 16),
        compare_func: dword(b, 24).clamp(1, 8) as u8,
        border_bits: [dword(b, 28), dword(b, 32), dword(b, 36), dword(b, 40)],
        unnormalized: false,
    })
}

/// `D3D12XBOX_SAMPLER_DESC` (108 bytes, public header layout): `Flags +0, FilterMag +4,
/// FilterMin +8, FilterMip +12, FilterZ +16, FilterMode +20, AddressU/V/W +24/+28/+32,
/// MinLOD +36, MaxLOD +40, MipLODBias +44, MaxAnisotropy +52, ComparisonFunc +64,
/// BorderColor[4] +68`. XY filters: 0 point, 1 bilinear, 2 aniso point, 3 aniso bilinear;
/// mip: 0 none, 1 point, 2 linear; mode: 0 lerp, 1 min, 2 max. Flags 0x1 = unnormalized.
pub fn decode_sampler_desc_x(b: &[u8]) -> Option<hamlet_vk::SamplerDesc> {
    if b.len() < SAMPLER_DESC_X_BYTES {
        return None;
    }
    let (mag, min, mip) = (dword(b, 4), dword(b, 8), dword(b, 12));
    let aniso = mag >= 2 || min >= 2;
    let addr = |o| dword(b, o).clamp(1, 5) as u8;
    Some(hamlet_vk::SamplerDesc {
        mag_linear: mag & 1 != 0,
        min_linear: min & 1 != 0,
        mip: mip.min(2) as u8,
        anisotropy: if aniso { dword(b, 52).clamp(1, 16) as u8 } else { 0 },
        reduction: dword(b, 20).min(2) as u8,
        address: [addr(24), addr(28), addr(32)],
        min_lod_bits: dword(b, 36),
        max_lod_bits: dword(b, 40),
        mip_bias_bits: dword(b, 44),
        compare_func: dword(b, 64).clamp(1, 8) as u8,
        border_bits: [dword(b, 68), dword(b, 72), dword(b, 76), dword(b, 80)],
        unnormalized: dword(b, 0) & 1 != 0,
    })
}

/// Title samplers by decoded desc: frontend sampler indices `4..128` (each with a compare
/// twin at `+128`), created by the presenter at the next `PresentX`.
#[derive(Default)]
pub struct SamplerTable {
    by_desc: std::collections::HashMap<hamlet_vk::SamplerDesc, u32>,
    pending: Vec<(u32, hamlet_vk::SamplerDesc)>,
    /// Descs that did not fit (they use the nearest fixed sampler).
    pub overflow: u64,
}

impl SamplerTable {
    /// Index for `desc` (allocating one on first use); `None` when the range is full.
    pub fn index_of(&mut self, desc: &hamlet_vk::SamplerDesc) -> Option<u32> {
        if let Some(i) = self.by_desc.get(desc) {
            return Some(*i);
        }
        let next = hamlet_vk::textures::TITLE_SAMPLER_BASE + self.by_desc.len() as u32;
        if next >= hamlet_vk::textures::COMPARE_SAMPLER_OFFSET {
            self.overflow += 1;
            return None;
        }
        self.by_desc.insert(*desc, next);
        self.pending.push((next, *desc));
        if std::env::var("HAMLET_SAMPLER_LOG").is_ok_and(|v| v == "1") {
            eprintln!("[hamlet-d3d12x] sampler {next}: {desc:?}");
        }
        Some(next)
    }

    pub fn take_pending(&mut self) -> Vec<(u32, hamlet_vk::SamplerDesc)> {
        std::mem::take(&mut self.pending)
    }

    pub fn len(&self) -> usize {
        self.by_desc.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_desc.is_empty()
    }
}

/// Nearest fixed presenter sampler for a decoded desc (table overflow).
fn fixed_sampler_index(d: &hamlet_vk::SamplerDesc) -> u32 {
    let linear = d.mag_linear || d.min_linear;
    let wrap = matches!(d.address[0], 1 | 2 | 5);
    (if linear { 0 } else { 2 }) + u32::from(wrap)
}

/// 16-byte sampler slot: dword 0 = presenter sampler index, dword 1 = tag, then the desc's
/// first dword. `xbox` selects the `D3D12XBOX_SAMPLER_DESC` layout.
unsafe fn write_sampler_slot(this: *mut c_void, desc: *const u32, dest: u64, xbox: bool) {
    let rt = unsafe { rt(this) };
    let len = if xbox { SAMPLER_DESC_X_BYTES } else { 52 };
    let bytes = if desc.is_null() { None } else { crate::sys::try_read(desc as usize, len) };
    if !rt.reg.descriptor_range_valid(dest as usize, 16) {
        rt.telemetry.record("ID3D12Device::DescriptorWrite(foreign-handle)");
        return;
    }
    let decoded = bytes.as_deref().and_then(|b| if xbox { decode_sampler_desc_x(b) } else { decode_sampler_desc(b) });
    let first = bytes.as_deref().map_or(0, |b| dword(b, 0));
    let index = match decoded {
        Some(d) => rt.presentation.samplers.lock().unwrap_or_else(|p| p.into_inner()).index_of(&d).unwrap_or_else(|| fixed_sampler_index(&d)),
        None => 0,
    };
    let q = [index as u64 | ((DESC_TAG_SAMPLER as u64) << 32), first as u64];
    if rt
        .reg
        .with_valid_descriptor_range(dest as usize, 16, || unsafe {
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, dest as *mut u8, 16);
        })
        .is_none()
    {
        rt.telemetry.record("ID3D12Device::DescriptorWrite(foreign-handle)");
    }
}

unsafe fn sampler_common(this: *mut c_void, desc: *const u32, dest: u64) {
    if let Some(t) = trace::on() {
        t.sampler(dest, "sampler", desc as usize, SAMPLER_DESC_BYTES);
    }
    unsafe { write_sampler_slot(this, desc, dest, false) };
}

/// 22
unsafe extern "system" fn dev_create_sampler(this: *mut c_void, desc: *const u32, dest: u64) {
    unsafe {
        rec(this, "CreateSampler");
        sampler_common(this, desc, dest);
    }
}

/// 61 — `CreateSamplerX(this, const D3D12XBOX_SAMPLER_DESC*, DestDescriptor)`.
unsafe extern "system" fn dev_create_sampler_x(this: *mut c_void, desc: *const c_void, dest: u64) {
    unsafe { rec(this, "CreateSamplerX") };
    if let Some(t) = trace::on() {
        t.sampler(dest, "sampler_x", desc as usize, SAMPLER_DESC_X_BYTES);
    }
    unsafe { write_sampler_slot(this, desc as *const u32, dest, true) };
}

/// `sizeof(D3D12XBOX_SHADER_RESOURCE_VIEW_DESC)`.
const PLACED_SRV_DESC_BYTES: usize = 64;

/// 70 — `CreatePlacedRawShaderResourceViewX(this, const D3D12_RESOURCE_DESC*,
/// const D3D12XBOX_SHADER_RESOURCE_VIEW_DESC*, DestDescriptor)`. The 64-byte desc is
/// `Format +0, ViewDimension +4, mapping +8, view union +16, ResourceLocation +40, ...`
/// (section 7.2). Buffer views get the native buffer encoding from `ResourceLocation`.
/// Texture2D views of non-render-target descs are tracked by `ResourceLocation` and get a
/// frontend bindless index the presenter uploads their texels into; other texture views read
/// the presenter's default texture (index 0).
unsafe extern "system" fn dev_create_placed_raw_srv_x(
    this: *mut c_void,
    resource_desc: *const ResourceDesc,
    desc: *const c_void,
    dest: u64,
) {
    let t_srv = crate::vk_bridge::timing_enabled().then(std::time::Instant::now);
    unsafe { rec(this, "CreatePlacedRawShaderResourceViewX") };
    crate::callring::amend_args([resource_desc as u64, desc as u64, dest]);
    if let Some(t) = trace::on() {
        t.placed_raw_srv(dest, resource_desc as usize, desc as usize);
    }
    let rt = unsafe { rt(this) };
    let mut b = [0u8; PLACED_SRV_DESC_BYTES];
    if desc.is_null() || !crate::sys::try_read_into(desc as usize, &mut b) {
        unsafe { rec(this, "CreatePlacedRawShaderResourceViewX(unreadable-desc)") };
        return;
    }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let location = q(40);
    crate::callring::amend_args([dest, location, ((u(4) as u64) << 32) | (u(0) as u64)]);
    let native = if u(4) == 11 {
        let loc = if location != 0 { location } else { q(16) };
        let guest = if loc != 0 { rt.gpu.guest_va_high_ok(loc, "as_srv_placed").unwrap_or(0) } else { 0 };
        [guest, 0]
    } else if u(4) == 1 {
        rt.buffer_view(location, u(0), q(16), u(24), u(28), u(32) & 1 != 0)
    } else {
        let view = crate::texsrc::SrvView::parse(&b[..36]).unwrap_or_else(|| crate::texsrc::SrvView::from_triple((u(0), u(4), u(16))));
        let mut rb = [0u8; std::mem::size_of::<ResourceDesc>()];
        if !resource_desc.is_null() && crate::sys::try_read_into(resource_desc as usize, &mut rb) {
            let rdesc: ResourceDesc = unsafe { std::ptr::read_unaligned(rb.as_ptr() as *const ResourceDesc) };
            let idx = if location != 0 { placed_texture_index(rt, &rdesc, view, location) } else { 0 };
            texture_slot(idx, &rdesc, view.dim, view.most_detailed, view.mip_levels, false)
        } else {
            [0, 0]
        }
    };
    if crate::bvh::bvh_trace_enabled() && u(4) == 11 {
        crate::bvh::trace_as_srv(rt, "CreatePlacedRawShaderResourceViewX", resource_desc as *mut c_void, &b, dest, native);
    }
    rt.write_view_slot(dest, native, location, DESC_TAG_SRV);
    if let Some(ts) = t_srv {
        rt.presentation.gap_prof.placed_srv_us.fetch_add(ts.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Frontend bindless index for a placed raw texture view at host `location` (0 = default).
fn placed_texture_index(rt: &D3D12XRuntime, desc: &ResourceDesc, view: crate::texsrc::SrvView, location: u64) -> u32 {
    // Render targets and UAV textures live in presenter images, not in this memory: a raw
    // view at a target/UAV's address samples that target's image (or a format/mip alias of it).
    if desc.flags & RESOURCE_FLAG_ALLOW_DEPTH_STENCIL == 0
        && let Some(target) = rt.resolve_target_at(location, desc, 0)
    {
        let req_fmt = if view.format != 0 { view.format } else { desc.format };
        return rt.target_srv_index_for(target as *mut c_void, req_fmt, Some(view));
    }
    if desc.flags & (RESOURCE_FLAG_ALLOW_RENDER_TARGET | RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
        rt.telemetry.record("ID3D12Device::CreatePlacedRawShaderResourceViewX(target-not-found)");
        return 0;
    }
    // m6 p3j: a placed 3D texture (the colour-grading LUTs) gets a volume image.
    if desc.dimension == RESOURCE_DIMENSION_TEXTURE3D {
        let len = resource::allocation_info(desc).size_in_bytes.max(crate::texsrc::gfx10_surface_bytes(desc).unwrap_or(0));
        return rt.sampled_volume_index(location, desc, location, len);
    }
    // Key placed raw SRVs by `location` only (never by `view.variant`): the title's texture
    // streamer upgrades mip-clamps (`most_detailed` / `mip_levels`) and recycles pool addresses
    // in place at `location`. Keying by variant leaks 4-6x stale mip copies in VRAM (~11 GiB!).
    let key = location;
    // Fast O(1), zero-allocation path for unchanged placed SRVs.
    let sig = crate::texsrc::shape_sig(desc, Some(view), crate::texsrc::detile_enabled());
    if let Some(idx) = rt.gpu.touch_sampled_fast(key, location, sig, crate::vk_bridge::present_count()) {
        return idx;
    }
    let len = resource::allocation_info(desc).size_in_bytes.max(crate::texsrc::gfx10_surface_bytes(desc).unwrap_or(0));
    match sampled_texture(key, None, desc, Some(view), location, len) {
        Ok(mut t) => {
            // m6 p3f: a texture placed in a GPU-only reservation has no memory at its own
            // address (472 to 609 such textures per run were "unreadable" and sampled as the
            // default texture): its texels are the pool pages mapped there, gathered at upload
            // time like a reserved resource's.
            if crate::sys::gpu_only_reservation_of(location as usize).is_some() {
                t.pages = true;
                rt.texsrc.page_views.fetch_add(1, Ordering::Relaxed);
            }
            if t.layers > 1 {
                rt.texsrc.array_views.fetch_add(1, Ordering::Relaxed);
            }
            if t.plan.is_tiled() {
                rt.texsrc.tiled_views.fetch_add(1, Ordering::Relaxed);
            }
            if !t.pages || rt.texsrc.any_mapped(t.ptr, t.bytes) {
                t.dirty = true;
            }
            rt.gpu.track_sampled(t)
        }
        Err(reason) => {
            rt.texsrc.fallback(location, reason, Some(desc));
            0
        }
    }
}

/// `sizeof(D3D12XBOX_UNORDERED_ACCESS_VIEW_DESC)`: `Format +0, ViewDimension +4,
/// view union +8 (Buffer: FirstElement +8, NumElements +16, StructureByteStride +20,
/// CounterOffsetInBytes +24, Flags +32), ResourceLocation +40`.
const PLACED_UAV_DESC_BYTES: usize = 64;

/// 71 — `CreatePlacedRawUnorderedAccessViewX(this, const D3D12_RESOURCE_DESC*,
/// const D3D12XBOX_UNORDERED_ACCESS_VIEW_DESC*, DestDescriptor)`.
///
/// Buffer views get the native buffer encoding from `ResourceLocation` (structured, typed, or
/// raw); texture/volume views resolve the presenter target/volume at `ResourceLocation` and
/// write its storage-image slot.
unsafe extern "system" fn dev_create_placed_raw_uav_x(
    this: *mut c_void,
    resource_desc: *const ResourceDesc,
    desc: *const c_void,
    dest: u64,
) {
    unsafe { rec(this, "CreatePlacedRawUnorderedAccessViewX") };
    crate::callring::amend_args([resource_desc as u64, desc as u64, dest]);
    let rt = unsafe { rt(this) };
    let Some(b) = (if desc.is_null() { None } else { crate::sys::try_read(desc as usize, PLACED_UAV_DESC_BYTES) }) else {
        unsafe { rec(this, "CreatePlacedRawUnorderedAccessViewX(unreadable-desc)") };
        return;
    };
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let view_fmt = u(0);
    let view_dim = u(4);
    let location = q(40);
    crate::callring::amend_args([dest, location, ((view_dim as u64) << 32) | (view_fmt as u64)]);
    let (native, slot_key) = if view_dim == 1 {
        (rt.buffer_view_ex(location, view_fmt, q(8), u(16), u(20), u(32) & 1 != 0, true), location)
    } else {
        let mip_slice = if matches!(view_dim, 2..=5 | 8) { u(8) } else { 0 };
        let plane_slice = match view_dim {
            4 => u(12),
            5 => u(20),
            _ => 0,
        };
        let (idx, resolved_target) = unsafe { placed_uav_texture_index(rt, resource_desc, view_fmt, mip_slice, plane_slice, location) };
        let nat = if let Some(rb) = (!resource_desc.is_null())
            .then(|| crate::sys::try_read(resource_desc as usize, std::mem::size_of::<ResourceDesc>()))
            .flatten()
        {
            let rdesc: ResourceDesc = unsafe { std::ptr::read_unaligned(rb.as_ptr() as *const ResourceDesc) };
            texture_slot(idx, &rdesc, view_dim, mip_slice, 1, true)
        } else {
            [idx as u64, 0]
        };
        (nat, resolved_target.unwrap_or(location))
    };
    rt.write_view_slot(dest, native, slot_key, DESC_TAG_UAV);
}

/// Storage slot and resolved presenter target key for a placed raw texture/volume UAV at host
/// `location` (`(0, None)` = default).
///
/// # Safety
/// `resource_desc` is read through [`crate::sys::try_read`] only.
unsafe fn placed_uav_texture_index(
    rt: &D3D12XRuntime,
    resource_desc: *const ResourceDesc,
    view_format: u32,
    mip: u32,
    plane_slice: u32,
    location: u64,
) -> (u32, Option<u64>) {
    if resource_desc.is_null() || location == 0 {
        return (0, None);
    }
    let Some(b) = crate::sys::try_read(resource_desc as usize, std::mem::size_of::<ResourceDesc>()) else { return (0, None) };
    let desc: ResourceDesc = unsafe { std::ptr::read_unaligned(b.as_ptr() as *const ResourceDesc) };
    if let Some(target) = rt.resolve_target_at(location, &desc, 0) {
        return (rt.texture_uav_index(target as *mut c_void, view_format, mip, plane_slice), Some(target));
    }
    rt.telemetry.record("ID3D12Device::CreatePlacedRawUnorderedAccessViewX(target-not-found)");
    (0, None)
}

/// 79
unsafe extern "system" fn dev_create_sampler2(this: *mut c_void, desc: *const u32, dest: u64) {
    unsafe {
        rec(this, "CreateSampler2");
        sampler_common(this, desc, dest);
    }
}

unsafe fn copy_descriptor_range(rt: &D3D12XRuntime, dst: u64, src: u64, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let ok = rt
        .reg
        .with_valid_descriptor_pair(dst as usize, src as usize, bytes, || unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, bytes);
        })
        .is_some();
    if !ok {
        rt.telemetry.record("ID3D12Device::CopyDescriptors(foreign-handle)");
    }
}

/// 23
unsafe extern "system" fn dev_copy_descriptors(
    this: *mut c_void,
    num_dst: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    num_src: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    heap_type: u32,
) {
    unsafe { rec(this, "CopyDescriptors") };
    crate::callring::amend_args([((heap_type as u64) << 32) | (num_dst as u64), dst_starts as u64, src_starts as u64]);
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let rt = unsafe { rt(this) };
    let inc = resource::descriptor_increment(heap_type) as u64;
    let size_at = |p: *const u32, i: usize| if p.is_null() { 1 } else { unsafe { *p.add(i) } };
    let (mut di, mut d_off, mut si, mut s_off) = (0usize, 0u32, 0usize, 0u32);
    while di < num_dst as usize && si < num_src as usize {
        let d_len = size_at(dst_sizes, di);
        let s_len = size_at(src_sizes, si);
        if d_off >= d_len {
            di += 1;
            d_off = 0;
            continue;
        }
        if s_off >= s_len {
            si += 1;
            s_off = 0;
            continue;
        }
        let n = (d_len - d_off).min(s_len - s_off);
        if n > 0 {
            let d = unsafe { *dst_starts.add(di) }.checked_add((d_off as u64).saturating_mul(inc));
            let s = unsafe { *src_starts.add(si) }.checked_add((s_off as u64).saturating_mul(inc));
            let bytes = (n as usize).checked_mul(inc as usize);
            if let (Some(d), Some(s), Some(bytes)) = (d, s, bytes) {
                unsafe { copy_descriptor_range(rt, d, s, bytes) };
                if let Some(t) = trace::on() {
                    t.copy_descriptors(d, s, n, inc as u32);
                }
            } else {
                rt.telemetry.record("ID3D12Device::CopyDescriptors(foreign-handle)");
            }
        }
        d_off += n;
        s_off += n;
    }
}

/// 24
unsafe extern "system" fn dev_copy_descriptors_simple(this: *mut c_void, n: u32, dst: u64, src: u64, heap_type: u32) {
    unsafe { rec(this, "CopyDescriptorsSimple") };
    crate::callring::amend_args([((heap_type as u64) << 32) | (n as u64), dst, src]);
    let inc = resource::descriptor_increment(heap_type) as usize;
    let Some(bytes) = (n as usize).checked_mul(inc) else {
        unsafe { rt(this) }.telemetry.record("ID3D12Device::CopyDescriptors(foreign-handle)");
        return;
    };
    unsafe { copy_descriptor_range(rt(this), dst, src, bytes) };
    if let Some(t) = trace::on() {
        t.copy_descriptors(dst, src, n, inc as u32);
    }
}

/// Combined allocation info for `num` descs laid out with `stride`, optionally filling
/// per-resource `D3D12_RESOURCE_ALLOCATION_INFO1` entries.
pub(crate) unsafe fn allocation_info_many(
    num: u32,
    descs: *const u8,
    stride: usize,
    infos1: *mut ResourceAllocationInfo1,
) -> ResourceAllocationInfo {
    let mut total = 0u64;
    // The combined alignment is the largest of the descs' (a 4 KiB-placed texture answers
    // 4 KiB; the title retries with `Alignment = 0` whenever the answer differs from what it
    // asked). `HAMLET_ALLOC_LINEAR=1`: the old 64 KiB floor.
    let mut align = if resource::alloc_linear() || num == 0 || descs.is_null() {
        resource::RESOURCE_PLACEMENT_ALIGNMENT
    } else {
        resource::SMALL_RESOURCE_PLACEMENT_ALIGNMENT
    };
    if !descs.is_null() {
        for i in 0..num.min(1 << 16) as usize {
            let d = unsafe { (descs.add(i * stride) as *const ResourceDesc).read_unaligned() };
            let info = resource::allocation_info(&d);
            if d.dimension != RESOURCE_DIMENSION_BUFFER {
                crate::services::diag_log(|| {
                    format!("allocinfo size={:#x} align={:#x} asked={:#x} {}", info.size_in_bytes, info.alignment, d.alignment, crate::services::desc_text(&d))
                });
            }
            let off = total.div_ceil(info.alignment) * info.alignment;
            if !infos1.is_null() {
                unsafe {
                    *infos1.add(i) = ResourceAllocationInfo1 { offset: off, alignment: info.alignment, size_in_bytes: info.size_in_bytes }
                };
            }
            total = off + info.size_in_bytes;
            align = align.max(info.alignment);
        }
    }
    ResourceAllocationInfo { size_in_bytes: total.max(align).div_ceil(align) * align, alignment: align }
}

/// 25 — Xbox `D3D12Device_Function_Table::GetResourceAllocationInfo`: free C function returning by value.
unsafe extern "system" fn dev_get_resource_allocation_info(
    this: *mut c_void,
    _mask: u32,
    num: u32,
    descs: *const ResourceDesc,
) -> ResourceAllocationInfo {
    unsafe {
        rec(this, "GetResourceAllocationInfo");
        allocation_info_many(num, descs as *const u8, size_of::<ResourceDesc>(), std::ptr::null_mut())
    }
}

/// 95 — Xbox `ID3D12Device4::GetResourceAllocationInfo1`: free C function returning by value.
unsafe extern "system" fn dev_get_resource_allocation_info1(
    this: *mut c_void,
    _mask: u32,
    num: u32,
    descs: *const ResourceDesc,
    infos1: *mut ResourceAllocationInfo1,
) -> ResourceAllocationInfo {
    unsafe {
        rec(this, "GetResourceAllocationInfo1");
        allocation_info_many(num, descs as *const u8, size_of::<ResourceDesc>(), infos1)
    }
}

/// 108 — Xbox `ID3D12Device8::GetResourceAllocationInfo2`: `D3D12_RESOURCE_DESC1` variant (64-byte stride).
unsafe extern "system" fn dev_get_resource_allocation_info2(
    this: *mut c_void,
    _mask: u32,
    num: u32,
    descs: *const ResourceDesc1,
    infos1: *mut ResourceAllocationInfo1,
) -> ResourceAllocationInfo {
    unsafe {
        rec(this, "GetResourceAllocationInfo2");
        allocation_info_many(num, descs as *const u8, size_of::<ResourceDesc1>(), infos1)
    }
}

/// 26 — Xbox `D3D12Device_Function_Table::GetCustomHeapProperties`: free C function returning by value.
unsafe extern "system" fn dev_get_custom_heap_properties(
    this: *mut c_void,
    node_mask: u32,
    heap_type: u32,
) -> HeapProperties {
    unsafe { rec(this, "GetCustomHeapProperties") };
    let cpu_page = match heap_type {
        2 => 2, // UPLOAD -> WRITE_COMBINE
        3 => 3, // READBACK -> WRITE_BACK
        _ => 1, // DEFAULT -> NOT_AVAILABLE
    };
    let nm = if node_mask == 0 { 1 } else { node_mask };
    HeapProperties {
        heap_type: 4, // CUSTOM
        cpu_page_property: cpu_page,
        memory_pool_preference: 1, // L0
        creation_node_mask: nm,
        visible_node_mask: nm,
    }
}

unsafe fn read_desc1(desc: *const ResourceDesc, is_desc1: bool) -> ResourceDesc1 {
    if is_desc1 {
        unsafe { *(desc as *const ResourceDesc1) }
    } else {
        ResourceDesc1::from_base(unsafe { *desc })
    }
}

unsafe fn finish_resource(
    this: *mut c_void,
    desc: *const ResourceDesc,
    is_desc1: bool,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    state: u32,
    placement: ResourcePlacement,
    ppv: *mut *mut c_void,
) -> HResult {
    if desc.is_null() || (heap_props.is_null() && matches!(placement, ResourcePlacement::Committed)) {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { read_desc1(desc, is_desc1) };
    let hp = if heap_props.is_null() {
        match &placement {
            ResourcePlacement::Placed { heap, .. } => match rt.proxy_of(*heap, iface::HEAP).map(|o| &o.state) {
                Some(ProxyState::Heap(h)) => h.desc.properties,
                _ => HeapProperties::default(),
            },
            _ => HeapProperties::default(),
        }
    } else {
        unsafe { *heap_props }
    };
    match rt.create_resource_proxy(this, d, hp, heap_flags, state, placement) {
        Ok(r) => unsafe { hand_out(r, ppv) },
        Err(hr) => {
            unsafe { null_out(ppv) };
            hr
        }
    }
}

/// 27
unsafe extern "system" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommittedResource");
        finish_resource(this, desc, false, heap_props, heap_flags, state, ResourcePlacement::Committed, ppv)
    }
}

/// 53 `CreateCommittedResource1(props, flags, desc, state, clear, session, riid, ppv)`
unsafe extern "system" fn dev_create_committed_resource1(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _session: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommittedResource1");
        finish_resource(this, desc, false, heap_props, heap_flags, state, ResourcePlacement::Committed, ppv)
    }
}

/// 69 `CreateCommittedResource2(props, flags, desc1, state, clear, session, riid, ppv)`
unsafe extern "system" fn dev_create_committed_resource2(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _session: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommittedResource2");
        finish_resource(this, desc, true, heap_props, heap_flags, state, ResourcePlacement::Committed, ppv)
    }
}

/// 76 `CreateCommittedResource3(props, flags, desc1, layout, clear, session, nCastable, pCastable, riid, ppv)`
unsafe extern "system" fn dev_create_committed_resource3(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    _clear: *const c_void,
    _session: *mut c_void,
    _n_castable: u32,
    _castable: *const u32,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommittedResource3");
        finish_resource(this, desc, true, heap_props, heap_flags, layout, ResourcePlacement::Committed, ppv)
    }
}

unsafe fn make_heap(this: *mut c_void, desc: *const HeapDesc, ppv: *mut *mut c_void) -> HResult {
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    match unsafe { rt(this) }.create_heap_proxy(this, unsafe { *desc }) {
        Ok(h) => unsafe { hand_out(h, ppv) },
        Err(hr) => {
            unsafe { null_out(ppv) };
            hr
        }
    }
}

/// 28
unsafe extern "system" fn dev_create_heap(this: *mut c_void, desc: *const HeapDesc, _riid: *const Guid, ppv: *mut *mut c_void) -> HResult {
    unsafe {
        rec(this, "CreateHeap");
        make_heap(this, desc, ppv)
    }
}

/// 54
unsafe extern "system" fn dev_create_heap1(
    this: *mut c_void,
    desc: *const HeapDesc,
    _session: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateHeap1");
        make_heap(this, desc, ppv)
    }
}

/// 29
unsafe extern "system" fn dev_create_placed_resource(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreatePlacedResource");
        finish_resource(this, desc, false, std::ptr::null(), 0, state, ResourcePlacement::Placed { heap, offset }, ppv)
    }
}

/// 70 `CreatePlacedResource1(heap, offset, desc1, state, clear, riid, ppv)`
unsafe extern "system" fn dev_create_placed_resource1(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreatePlacedResource1");
        finish_resource(this, desc, true, std::ptr::null(), 0, state, ResourcePlacement::Placed { heap, offset }, ppv)
    }
}

/// 77 `CreatePlacedResource2(heap, offset, desc1, layout, clear, nCastable, pCastable, riid, ppv)`
unsafe extern "system" fn dev_create_placed_resource2(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResourceDesc,
    layout: u32,
    _clear: *const c_void,
    _n_castable: u32,
    _castable: *const u32,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreatePlacedResource2");
        finish_resource(this, desc, true, std::ptr::null(), 0, layout, ResourcePlacement::Placed { heap, offset }, ppv)
    }
}

/// 30
unsafe extern "system" fn dev_create_reserved_resource(
    this: *mut c_void,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateReservedResource");
        finish_resource(this, desc, false, std::ptr::null(), 0, state, ResourcePlacement::Reserved, ppv)
    }
}

/// 55 `CreateReservedResource1(desc, state, clear, session, riid, ppv)`
unsafe extern "system" fn dev_create_reserved_resource1(
    this: *mut c_void,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _session: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateReservedResource1");
        finish_resource(this, desc, false, std::ptr::null(), 0, state, ResourcePlacement::Reserved, ppv)
    }
}

/// 78 `CreateReservedResource2(desc, layout, clear, session, nCastable, pCastable, riid, ppv)`
unsafe extern "system" fn dev_create_reserved_resource2(
    this: *mut c_void,
    desc: *const ResourceDesc,
    layout: u32,
    _clear: *const c_void,
    _session: *mut c_void,
    _n_castable: u32,
    _castable: *const u32,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateReservedResource2");
        finish_resource(this, desc, false, std::ptr::null(), 0, layout, ResourcePlacement::Reserved, ppv)
    }
}

/// 31 `CreateSharedHandle(object, attributes, access, name, pHandle)`
unsafe extern "system" fn dev_create_shared_handle(
    this: *mut c_void,
    object: *mut c_void,
    _attrs: *const c_void,
    _access: u32,
    _name: *const u16,
    p_handle: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateSharedHandle") };
    let rt = unsafe { rt(this) };
    if p_handle.is_null() || rt.any_proxy(object).is_none() {
        return E_INVALIDARG;
    }
    unsafe {
        proxy::com_add_ref(object);
        *p_handle = rt.reg.new_shared_handle(object) as *mut c_void;
    }
    S_OK
}

/// 32 `OpenSharedHandle(handle, riid, ppv)`
unsafe extern "system" fn dev_open_shared_handle(this: *mut c_void, h: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "OpenSharedHandle") };
    let rt = unsafe { rt(this) };
    match rt.reg.shared_handle_object(h as usize) {
        Some(o) if !ppv.is_null() && rt.any_proxy(o).is_some() => unsafe {
            proxy::com_add_ref(o);
            *ppv = o;
            S_OK
        },
        _ => {
            unsafe { null_out(ppv) };
            E_INVALIDARG
        }
    }
}

/// 36
unsafe extern "system" fn dev_create_fence(this: *mut c_void, initial: u64, flags: u32, _riid: *const Guid, ppv: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "CreateFence") };
    let f = unsafe { rt(this) }.create_fence_proxy(this, initial, flags);
    unsafe { hand_out(f, ppv) }
}

/// 37
unsafe extern "system" fn dev_get_device_removed_reason(this: *mut c_void) -> HResult {
    unsafe { rec(this, "GetDeviceRemovedReason") };
    S_OK
}

unsafe fn footprints_common(
    desc: *const ResourceDesc,
    first: u32,
    num: u32,
    base: u64,
    layouts: *mut PlacedSubresourceFootprint,
    num_rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    if desc.is_null() {
        if !total.is_null() {
            unsafe { *total = u64::MAX };
        }
        return;
    }
    let d = unsafe { *desc };
    let count = resource::subresource_count(&d);
    if first >= count || num > count - first {
        if !total.is_null() {
            unsafe { *total = u64::MAX };
        }
        return;
    }
    let (fps, sum) = resource::copyable_footprints(&d, first, num, base);
    for (i, (p, info)) in fps.iter().enumerate() {
        unsafe {
            if !layouts.is_null() {
                *layouts.add(i) = *p;
            }
            if !num_rows.is_null() {
                *num_rows.add(i) = info.num_rows;
            }
            if !row_sizes.is_null() {
                *row_sizes.add(i) = info.row_size_in_bytes;
            }
        }
    }
    if !total.is_null() {
        unsafe { *total = sum };
    }
}

/// 38
unsafe extern "system" fn dev_get_copyable_footprints(
    this: *mut c_void,
    desc: *const ResourceDesc,
    first: u32,
    num: u32,
    base: u64,
    layouts: *mut PlacedSubresourceFootprint,
    num_rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    unsafe {
        rec(this, "GetCopyableFootprints");
        footprints_common(desc, first, num, base, layouts, num_rows, row_sizes, total);
    }
}

/// 72 — `D3D12_RESOURCE_DESC1` variant (same prefix).
unsafe extern "system" fn dev_get_copyable_footprints1(
    this: *mut c_void,
    desc: *const ResourceDesc,
    first: u32,
    num: u32,
    base: u64,
    layouts: *mut PlacedSubresourceFootprint,
    num_rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    unsafe {
        rec(this, "GetCopyableFootprints1");
        footprints_common(desc, first, num, base, layouts, num_rows, row_sizes, total);
    }
}

/// 39 — `CreateQueryHeap(const D3D12_QUERY_HEAP_DESC *pDesc, REFIID riid, void **ppvHeap)`
unsafe extern "system" fn dev_create_query_heap(this: *mut c_void, desc: *const c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> HResult {
    unsafe { rec(this, "CreateQueryHeap") };
    let (heap_type, count) = crate::sys::try_read(desc as usize, 12)
        .map(|b| (dword(&b, 0), dword(&b, 4)))
        .unwrap_or((0, 0));
    crate::hwstate::note(|| format!("CreateQueryHeap type={heap_type} count={count}"));
    let q = unsafe { rt(this) }.new_child_proxy(this, "ID3D12QueryHeap", ProxyState::QueryHeap { heap_type, count });
    unsafe { hand_out(q, ppv) }
}

/// 41
/// `HAMLET_3D_LOG=1`: log command signatures, `ExecuteIndirect` calls and draws of PSOs
/// without a compiled program (m6 3D-readiness measurement hooks).
pub fn log_3d() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAMLET_3D_LOG").is_ok_and(|v| v == "1"))
}

/// Parsed `D3D12_COMMAND_SIGNATURE_DESC`: byte stride and `(type, param0)` pairs
/// (where `param0` is `ByteSize` for `X_PADDING = 100`).
#[derive(Debug, Clone)]
pub struct CommandSigDesc {
    pub stride: u32,
    pub args: Vec<(u32, u32)>,
}

/// Command signature -> [`CommandSigDesc`]: how `ExecuteIndirect` lowers its arguments (and the
/// `HAMLET_3D_LOG` log).
pub static COMMAND_SIGNATURES: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<usize, CommandSigDesc>>> =
    std::sync::LazyLock::new(Default::default);

/// `D3D12_INDIRECT_ARGUMENT_TYPE` name (Xbox types from 100).
pub fn indirect_arg_name(t: u32) -> &'static str {
    match t {
        0 => "DRAW",
        1 => "DRAW_INDEXED",
        2 => "DISPATCH",
        3 => "VERTEX_BUFFER_VIEW",
        4 => "INDEX_BUFFER_VIEW",
        5 => "CONSTANT",
        6 => "CBV",
        7 => "SRV",
        8 => "UAV",
        9 => "DISPATCH_RAYS",
        10 => "DISPATCH_MESH",
        100 => "X_PADDING",
        101 => "X_PRIMITIVE_TOPOLOGY",
        102 => "X_DESCRIPTOR_TABLE",
        103 => "X_PIPELINE_STATE",
        104 => "X_DISPATCHX",
        105 => "X_DISPATCH_L2",
        106 => "X_DPBB_BREAK_BATCH",
        107 => "X_DISPATCH_MESH_X",
        108 => "X_FLUSH_PIPELINEX",
        109 => "X_COMPUTE_SHADER_LAUNCH_PARAMETERSX",
        _ => "?",
    }
}

/// `D3D12_COMMAND_SIGNATURE_DESC { u32 ByteStride; u32 NumArgumentDescs; ptr pArgumentDescs @8;
/// u32 NodeMask @16 }` with 16-byte `{ u32 Type; union }` argument descs, as one log line.
pub fn describe_command_signature(desc: *const c_void) -> Option<String> {
    let h = crate::sys::try_read(desc as usize, 24)?;
    let stride = dword(&h, 0);
    let n = dword(&h, 4).min(64);
    let args_ptr = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let node = dword(&h, 16);
    let args = crate::sys::try_read(args_ptr as usize, 16 * n as usize).unwrap_or_default();
    let list: Vec<String> = args
        .chunks_exact(16)
        .map(|a| format!("{}({:#x},{:#x},{:#x})", indirect_arg_name(dword(a, 0)), dword(a, 4), dword(a, 8), dword(a, 12)))
        .collect();
    Some(format!("stride={stride} args={n} node={node:#x} [{}]", list.join(" ")))
}

unsafe extern "system" fn dev_create_command_signature(
    this: *mut c_void,
    desc: *const c_void,
    root_sig: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateCommandSignature") };
    let s = unsafe { rt(this) }.new_child_proxy(this, "ID3D12CommandSignature", ProxyState::None);
    if let Some(h) = crate::sys::try_read(desc as usize, 24) {
        let n = dword(&h, 4).min(64) as usize;
        let args_ptr = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let raw_args = crate::sys::try_read(args_ptr as usize, 16 * n).unwrap_or_default();
        let stride = dword(&h, 0);
        let args: Vec<(u32, u32)> = raw_args.chunks_exact(16).map(|a| (dword(a, 0), dword(a, 4))).collect();
        crate::cmd::log_distinct_indirect_sig(stride, &args);
        COMMAND_SIGNATURES
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(s as usize, CommandSigDesc { stride, args });
    }
    if log_3d() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let i = N.fetch_add(1, Ordering::Relaxed);
        if i < 64 {
            eprintln!(
                "[hamlet-d3d12x] command-signature #{i} sig=0x{:x} root_sig=0x{:x} {}",
                s as usize,
                root_sig as usize,
                describe_command_signature(desc).unwrap_or_else(|| "(desc unreadable)".into())
            );
        }
    }
    unsafe { hand_out(s, ppv) }
}

/// 43 — Xbox `D3D12Device_Function_Table::GetAdapterLuid`: 8-byte `LUID` returned directly in `RAX`.
unsafe extern "system" fn dev_get_adapter_luid(this: *mut c_void) -> u64 {
    unsafe { rec(this, "GetAdapterLuid") };
    (1u64 << 32) | 0x4C4D_4148u64
}

/// 44 — `CreatePlacedResourceX(this, gpu_va, desc, state, clear, riid, ppv)`
unsafe extern "system" fn dev_create_placed_resource_x(
    this: *mut c_void,
    gpu_va: u64,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreatePlacedResourceX");
        finish_resource(
            this,
            desc,
            false,
            std::ptr::null(),
            0,
            state,
            ResourcePlacement::PlacedAtAddress { gpu_va },
            ppv,
        )
    }
}

/// 48 — `CreateCommandQueueX(this, desc, riid, ppv)`
unsafe extern "system" fn dev_create_command_queue_x(
    this: *mut c_void,
    desc: *const CommandQueueDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommandQueueX");
        make_queue(this, desc, ppv)
    }
}

/// 55 — `CreateDerivedGraphicsPipelineStateX(this, pSrcPso, numDescs, pDescs, riid, ppDerivedPso)`
unsafe extern "system" fn dev_create_derived_graphics_pipeline_state_x(
    this: *mut c_void,
    src_pso: *mut c_void,
    num_descs: u32,
    descs: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    /// `sizeof(D3D12XBOX_DERIVED_GRAPHICS_STATE_DESC)`: type + union (largest: blend desc).
    const DESC_BYTES: usize = 332;
    unsafe { rec(this, "CreateDerivedGraphicsPipelineStateX") };
    let rt = unsafe { rt(this) };
    let (stages, root_signature, native) = match rt.proxy_of(src_pso, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => (p.stages.clone(), p.root_signature, p.native.clone()),
        _ => (Vec::new(), 0, None),
    };
    let native = native.map(|mut n| {
        unsafe { apply_derived_overrides(&mut n, num_descs, descs as *const u8, DESC_BYTES) };
        n
    });
    let p = rt.new_pso_proxy(this, PsoState::new("DerivedGraphicsX", stages, root_signature).with_native(native));
    if let Some(t) = trace::on() {
        t.pso_derived(p as usize, "CreateDerivedGraphicsPipelineStateX", src_pso as usize, num_descs, descs as usize, DESC_BYTES);
    }
    unsafe { hand_out(p, ppv) }
}

/// 57 — `DeserializeGraphicsPipelineStateX(this, pDeserializeState, riid, ppPipelineState)`
unsafe extern "system" fn dev_deserialize_graphics_pipeline_state_x(
    this: *mut c_void,
    desc: *const pso::DeserializeGraphicsPsoX,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "DeserializeGraphicsPipelineStateX") };
    if !proxy::plausible_ptr(desc) {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { &*desc };
    let stages = unsafe { pso::capture_deserialized_graphics(rt, d) };
    let native = unsafe { pso::native_from_deserialized(d) };
    let (packet, metadata) = if log_3d() { unsafe { pso::deserialized_blobs(d) } } else { (Vec::new(), Vec::new()) };
    let p = rt.new_pso_proxy(
        this,
        PsoState::new("DeserializedGraphicsX", stages, d.p_root_signature as usize).with_native(native).with_packet(packet, metadata),
    );
    if let Some(t) = trace::on() {
        t.pso_deserialized_graphics(p as usize, d);
    }
    unsafe { hand_out(p, ppv) }
}

/// 60 — `CreateGraphicsPipelineStateX(this, baseDesc, numExt, extDescs, riid, ppv)`
unsafe extern "system" fn dev_create_graphics_pipeline_state_x(
    this: *mut c_void,
    desc: *const GraphicsPipelineStateDescPrefix,
    _num_ext: u32,
    _ext: *const c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateGraphicsPipelineStateX");
        dev_create_graphics_pipeline_state(this, desc, riid, ppv)
    }
}

/// 62 — `CreateComputePipelineStateX(this, baseDesc, numExt, extDescs, riid, ppv)`
unsafe extern "system" fn dev_create_compute_pipeline_state_x(
    this: *mut c_void,
    desc: *const ComputePipelineStateDesc,
    _num_ext: u32,
    _ext: *const c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateComputePipelineStateX");
        dev_create_compute_pipeline_state(this, desc, riid, ppv)
    }
}

/// 63 — `CreateDerivedComputePipelineStateX(this, pSrcPso, numDescs, pDescs, riid, ppDerivedPso)`
unsafe extern "system" fn dev_create_derived_compute_pipeline_state_x(
    this: *mut c_void,
    src_pso: *mut c_void,
    num_descs: u32,
    descs: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    /// `sizeof(D3D12XBOX_DERIVED_COMPUTE_STATE_DESC)`: type + compute shader limits.
    const DESC_BYTES: usize = 28;
    unsafe { rec(this, "CreateDerivedComputePipelineStateX") };
    let rt = unsafe { rt(this) };
    let (stages, root_signature, compute) = match rt.proxy_of(src_pso, iface::PIPELINE_STATE).map(|o| &o.state) {
        Some(ProxyState::Pso(p)) => (p.stages.clone(), p.root_signature, p.compute.clone()),
        _ => (Vec::new(), 0, None),
    };
    // The derived descs only change compute-shader limits; the program is the source's.
    let p = rt.new_pso_proxy(this, PsoState::new("DerivedComputeX", stages, root_signature).with_compute(compute));
    if let Some(t) = trace::on() {
        t.pso_derived(p as usize, "CreateDerivedComputePipelineStateX", src_pso as usize, num_descs, descs as usize, DESC_BYTES);
    }
    unsafe { hand_out(p, ppv) }
}

/// 67 — `DeserializeComputePipelineStateX(this, pDeserializeState, riid, ppPipelineState)`
unsafe extern "system" fn dev_deserialize_compute_pipeline_state_x(
    this: *mut c_void,
    desc: *const pso::DeserializeComputePsoX,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "DeserializeComputePipelineStateX") };
    if !proxy::plausible_ptr(desc) {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { &*desc };
    let stages = unsafe { pso::capture_deserialized_compute(rt, d) };
    let compute = unsafe { pso::native_compute_from_deserialized(d) };
    let p = rt.new_pso_proxy(
        this,
        PsoState::new("DeserializedComputeX", stages, d.p_root_signature as usize).with_compute(compute),
    );
    if let Some(t) = trace::on() {
        t.pso_deserialized_compute(p as usize, d);
    }
    unsafe { hand_out(p, ppv) }
}

/// 73 — `CreateCommandListX(this, desc, alloc, initialPso, riid, ppv)`
unsafe extern "system" fn dev_create_command_list_x(
    this: *mut c_void,
    desc: *const u32,
    alloc: *mut c_void,
    initial_pso: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommandListX");
        let list_type = if desc.is_null() { 0 } else { *desc };
        dev_create_command_list(this, 0, list_type, alloc, initial_pso, riid, ppv)
    }
}

/// 76 — `CreateCommittedResourceX(this, props, flags, desc, state, clear, riid, ppv)`
unsafe extern "system" fn dev_create_committed_resource_x(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreateCommittedResourceX");
        finish_resource(this, desc, false, heap_props, heap_flags, state, ResourcePlacement::Committed, ppv)
    }
}

/// 44 — pipeline libraries are reported unsupported (documented fallback path).
unsafe extern "system" fn dev_create_pipeline_library(
    this: *mut c_void,
    _blob: *const c_void,
    _len: usize,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe {
        rec(this, "CreatePipelineLibrary");
        null_out(ppv);
    }
    DXGI_ERROR_UNSUPPORTED
}

/// 45 `SetEventOnMultipleFenceCompletion(fences, values, n, flags, event)`
unsafe extern "system" fn dev_set_event_on_multiple_fence_completion(
    this: *mut c_void,
    fences: *const *mut c_void,
    values: *const u64,
    n: u32,
    flags: u32,
    event: *mut c_void,
) -> HResult {
    unsafe { rec(this, "SetEventOnMultipleFenceCompletion") };
    if fences.is_null() || values.is_null() {
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let any = flags == 1;
    let mut states = Vec::new();
    for i in 0..n.min(1024) as usize {
        let (f, v) = unsafe { (*fences.add(i), *values.add(i)) };
        match rt.fence_state(f) {
            Some(s) => {
                if s.value.load(Ordering::Acquire) < v {
                    rt.presentation.signals.flush_open_for(f, v);
                }
                states.push((s, v))
            }
            None => return E_INVALIDARG,
        }
    }
    let done = |(s, v): &(&resource::FenceState, u64)| s.value.load(Ordering::Acquire) >= *v;
    let satisfied = if any { states.iter().any(done) } else { states.iter().all(done) };
    if satisfied {
        crate::sys::set_event(event);
    } else {
        // Approximation: arm the event on each unfinished fence.
        unsafe { rec(this, "SetEventOnMultipleFenceCompletion(deferred)") };
        for (s, v) in states.iter().filter(|x| !done(x)) {
            s.set_event_on_completion(*v, event);
        }
    }
    S_OK
}

/// 47 `CreatePipelineState(D3D12_PIPELINE_STATE_STREAM_DESC*, riid, ppv)`
unsafe extern "system" fn dev_create_pipeline_state(
    this: *mut c_void,
    desc: *const PipelineStateStreamDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreatePipelineState") };
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let d = unsafe { *desc };
    let walk = unsafe { pso::walk_pipeline_stream(rt, d.p_pipeline_state_subobject_stream as *const u8, d.size_in_bytes) };
    if let Some(ty) = walk.stopped_at_unknown_type {
        unsafe { rec(this, &format!("CreatePipelineState(unknown-subobject-type={ty})")) };
    }
    let kind = if walk.stages.iter().any(|s| s.0 == CapturedStage::Compute) { "Stream(Compute)" } else { "Stream(Graphics)" };
    let traced = trace::on().map(|t| (t, walk.stages.clone()));
    let native = walk.native();
    let p = rt.new_pso_proxy(this, PsoState::new(kind, walk.stages, walk.root_signature).with_native(native));
    if let Some((t, stages)) = traced {
        t.pso_stream(p as usize, walk.root_signature, &stages, d.p_pipeline_state_subobject_stream as usize, d.size_in_bytes);
    }
    unsafe { hand_out(p, ppv) }
}

/// 62 `CreateStateObject(desc, riid, ppv)` — captures DXIL libraries.
unsafe extern "system" fn dev_create_state_object(
    this: *mut c_void,
    desc: *const StateObjectDesc,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    unsafe { rec(this, "CreateStateObject") };
    if desc.is_null() {
        unsafe { null_out(ppv) };
        return E_INVALIDARG;
    }
    let rt = unsafe { rt(this) };
    let stages = unsafe { pso::capture_state_object(rt, &*desc) };
    let st = PsoState::new("StateObject", stages, 0);
    let o = rt.new_child_proxy(this, "ID3D12StateObject", ProxyState::Pso(st));
    unsafe { hand_out(o, ppv) }
}

/// 68 — `GetGpuHardwareConfigurationX(this, pConfig)`: 16-byte struct (`u64 freq_hz`, `u32 hw_ver=5` Series X).
unsafe extern "system" fn dev_get_gpu_hardware_configuration_x(this: *mut c_void, out: *mut u8) -> HResult {
    unsafe { rec(this, "GetGpuHardwareConfigurationX") };
    if proxy::plausible_ptr(out) {
        unsafe {
            (out as *mut u64).write_unaligned(1_825_000_000);
            (out.add(8) as *mut u32).write_unaligned(5); // Series X retail
            (out.add(12) as *mut u32).write_unaligned(0);
        }
    }
    S_OK
}

/// 80 — `WaitFrameEventX(this, eventType, timeoutMs, pExtraInfo, pFrameToken)`
unsafe extern "system" fn dev_wait_frame_event_x(
    this: *mut c_void,
    _event_type: u32,
    _timeout_ms: u32,
    _extra: *mut c_void,
    out_token: *mut u64,
) -> HResult {
    static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
    unsafe { rec(this, "WaitFrameEventX") };
    unsafe { rt(this) }.pace_frame_event();
    if proxy::plausible_ptr(out_token) {
        unsafe { *out_token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) };
    }
    S_OK
}

/// 102
unsafe extern "system" fn dev_get_raytracing_prebuild_info(
    this: *mut c_void,
    inputs: *const BuildRaytracingInputsPrefix,
    out: *mut RaytracingPrebuildInfo,
) {
    unsafe {
        rec(this, "GetRaytracingAccelerationStructurePrebuildInfo");
        crate::bvh::write_real_prebuild_info(inputs, std::ptr::null(), out);
    }
}

/// 116 — 4-argument Xbox variant `(this, pInputs, pExtraOptions, pInfo)` (C2 audit fix).
unsafe extern "system" fn dev_get_raytracing_prebuild_info_x(
    this: *mut c_void,
    inputs: *const BuildRaytracingInputsPrefix,
    extra_options: *const c_void,
    out: *mut RaytracingPrebuildInfo,
) {
    unsafe {
        rec(this, "GetRaytracingAccelerationStructurePrebuildInfoX");
        crate::bvh::write_real_prebuild_info(inputs, extra_options, out);
    }
}

pub static DEVICE_VTBL: RawVtbl<140> = {
    let mut t = fallback_slots!(device_unimpl_slot, 140);
    proxy::fill_object(&mut t);
    // Verified Xbox Series X|S D3D12Device11_Function_Table (139 slots: 0..138).
    set_named!(t, device_named_slot;
        33 34 35 40 42
        45 46 47 49 50 51 52 53 54 55 56 57 58 59 63 64 65 66 67 68 69 71 72 74 75 77 78 79 80 81 82
        85 87 88 89 91 96 97 98 99 100 103 104 105 106 107 111 113 114 115 117 118 119 120 121 122 123 125 126
        131 132 134 135 136 137 138);
    // Base ID3D12Device (7..43)
    t[7] = dev_get_node_count as *const ();
    t[8] = dev_create_command_queue as *const ();
    t[9] = dev_create_command_allocator as *const ();
    t[10] = dev_create_graphics_pipeline_state as *const ();
    t[11] = dev_create_compute_pipeline_state as *const ();
    t[12] = dev_create_command_list as *const ();
    t[13] = dev_check_feature_support as *const ();
    t[14] = dev_create_descriptor_heap as *const ();
    t[15] = dev_get_descriptor_handle_increment_size as *const ();
    t[16] = dev_create_root_signature as *const ();
    t[17] = dev_create_constant_buffer_view as *const ();
    t[18] = dev_create_shader_resource_view as *const ();
    t[19] = dev_create_unordered_access_view as *const ();
    t[20] = dev_create_render_target_view as *const ();
    t[21] = dev_create_depth_stencil_view as *const ();
    t[22] = dev_create_sampler as *const ();
    t[23] = dev_copy_descriptors as *const ();
    t[24] = dev_copy_descriptors_simple as *const ();
    t[25] = dev_get_resource_allocation_info as *const ();
    t[26] = dev_get_custom_heap_properties as *const ();
    t[27] = dev_create_committed_resource as *const ();
    t[28] = dev_create_heap as *const ();
    t[29] = dev_create_placed_resource as *const ();
    t[30] = dev_create_reserved_resource as *const ();
    t[31] = dev_create_shared_handle as *const ();
    t[32] = dev_open_shared_handle as *const ();
    t[36] = dev_create_fence as *const ();
    t[37] = dev_get_device_removed_reason as *const ();
    t[38] = dev_get_copyable_footprints as *const ();
    t[39] = dev_create_query_heap as *const ();
    t[41] = dev_create_command_signature as *const ();
    t[43] = dev_get_adapter_luid as *const ();
    // Xbox extensions (44..82)
    t[44] = dev_create_placed_resource_x as *const ();
    t[48] = dev_create_command_queue_x as *const ();
    t[55] = dev_create_derived_graphics_pipeline_state_x as *const ();
    t[57] = dev_deserialize_graphics_pipeline_state_x as *const ();
    t[60] = dev_create_graphics_pipeline_state_x as *const ();
    t[61] = dev_create_sampler_x as *const ();
    t[62] = dev_create_compute_pipeline_state_x as *const ();
    t[63] = dev_create_derived_compute_pipeline_state_x as *const ();
    t[67] = dev_deserialize_compute_pipeline_state_x as *const ();
    t[68] = dev_get_gpu_hardware_configuration_x as *const ();
    t[70] = dev_create_placed_raw_srv_x as *const ();
    t[71] = dev_create_placed_raw_uav_x as *const ();
    t[73] = dev_create_command_list_x as *const ();
    t[76] = dev_create_committed_resource_x as *const ();
    t[80] = dev_wait_frame_event_x as *const ();
    // ID3D12Device1..11 (83..138)
    t[83] = dev_create_pipeline_library as *const ();
    t[84] = dev_set_event_on_multiple_fence_completion as *const ();
    t[86] = dev_create_pipeline_state as *const ();
    t[90] = dev_create_command_list1 as *const ();
    t[92] = dev_create_committed_resource1 as *const ();
    t[93] = dev_create_heap1 as *const ();
    t[94] = dev_create_reserved_resource1 as *const ();
    t[95] = dev_get_resource_allocation_info1 as *const ();
    t[101] = dev_create_state_object as *const ();
    t[102] = dev_get_raytracing_prebuild_info as *const ();
    t[108] = dev_get_resource_allocation_info2 as *const ();
    t[109] = dev_create_committed_resource2 as *const ();
    t[110] = dev_create_placed_resource1 as *const ();
    t[112] = dev_get_copyable_footprints1 as *const ();
    t[116] = dev_get_raytracing_prebuild_info_x as *const (); // GetRaytracingAccelerationStructurePrebuildInfoX
    t[124] = dev_create_command_queue1 as *const ();
    t[127] = dev_create_committed_resource3 as *const ();
    t[128] = dev_create_placed_resource2 as *const ();
    t[129] = dev_create_reserved_resource2 as *const ();
    t[130] = dev_create_sampler2 as *const ();
    t[133] = dev_create_placed_resource_x as *const (); // CreatePlacedResourceX1
    RawVtbl(t)
};
