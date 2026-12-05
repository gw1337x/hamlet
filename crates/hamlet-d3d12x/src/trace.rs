//! Opt-in draw forensics: `HAMLET_TRACE_DRAWS=<path.json>`.
//!
//! Off by default. Every hook is `if let Some(t) = trace::on()`, i.e. one `OnceLock` load
//! and a branch, so an untraced run does no extra work.
//!
//! When on, the trace records, for the first `HAMLET_TRACE_FRAMES` presents (default 8) and
//! optionally one later frame (`HAMLET_TRACE_LATE=<index>`):
//! * every command-list and queue call in execution order, with arguments;
//! * at each draw, the bound state: pipeline, root signature, root arguments, vertex/index
//!   buffer views with the first bytes of their memory, render targets, and the descriptor
//!   slots behind each bound table together with the call that created each slot (a table
//!   outside every descriptor heap is dumped as raw 32-byte slots);
//! * every descriptor write and copy the device saw during the frame, with the memory each
//!   buffer view points at as it reads at `PresentX`;
//! * the creation records of every pipeline state and root signature those draws reference
//!   (raw `pPacket` / `pMetaData` bytes, shader hashes, raw root-signature descs);
//! * every `XGTextureAddressComputer::CopyIntoSubresource` call.
//!
//! The file is written when the last wanted frame is presented and again by
//! [`flush`]. Raw structures are dumped as hex so the layout is decoded offline.

use crate::D3D12XRuntime;
use crate::capture::CapturedStage;
use crate::com::{DescriptorHeapDesc, ResourceDesc, RootSignatureDescPrefix};
use crate::proxy::{ProxyObject, ProxyState, iface};
use crate::pso::{DeserializeComputePsoX, DeserializeGraphicsPsoX, DeserializeShaderX};
use crate::resource::Backing;
use crate::sys;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Events kept per command list between two resets.
const MAX_LIST_EVENTS: usize = 8192;
/// Descriptor slots dumped behind one bound table.
const MAX_TABLE_SLOTS: usize = 16;
/// Largest raw blob (packet, metadata, desc array) copied into the trace.
const MAX_BLOB: usize = 256 * 1024;
/// Bytes scanned per texture for the non-zero check.
const MAX_SCAN: usize = 32 << 20;
/// 32-byte slots dumped at a descriptor table that lies outside every descriptor heap.
const FOREIGN_TABLE_SLOTS: usize = 8;
/// Descriptor writes and copies kept per recorded frame.
const MAX_FRAME_DESCRIPTOR_EVENTS: usize = 512;
/// Bytes dumped behind a root view address or a native buffer descriptor.
const ROOT_MEMORY_BYTES: usize = 1024;
/// Bytes dumped at the start of each bound vertex / index buffer view.
const VERTEX_HEAD_BYTES: usize = 128;

static TRACE: OnceLock<Option<Trace>> = OnceLock::new();

/// The active trace, if `HAMLET_TRACE_DRAWS` is set and the wanted frames are not done yet.
pub(crate) fn on() -> Option<&'static Trace> {
    TRACE.get_or_init(Trace::from_env).as_ref().filter(|t| !t.done.load(Ordering::Relaxed))
}

/// Write the trace file with whatever was captured so far (no-op when tracing is off).
pub fn flush() {
    if let Some(Some(t)) = TRACE.get() {
        t.write();
    }
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

fn px(v: usize) -> String {
    format!("0x{v:x}")
}

/// Hex of `len` bytes at `addr`, or null when the range is not readable.
fn mem_hex(addr: usize, len: usize) -> Value {
    if addr < crate::proxy::MIN_PLAUSIBLE_PTR || len == 0 {
        return Value::Null;
    }
    sys::try_read(addr, len.min(MAX_BLOB)).map_or(Value::Null, |b| Value::String(hex(&b)))
}

fn resource_desc_json(d: &ResourceDesc) -> Value {
    json!({
        "dimension": d.dimension, "width": d.width, "height": d.height,
        "depth_or_array": d.depth_or_array_size, "mips": d.mip_levels, "format": d.format,
        "samples": d.sample_desc.count, "layout": d.layout, "flags": d.flags,
    })
}

/// One command recorded by a typed command-list handler.
pub(crate) enum Cmd {
    Reset { pso: usize },
    SetPso(usize),
    RootSig { gfx: bool, ptr: usize },
    Heaps(Vec<usize>),
    RootTable { gfx: bool, index: u32, handle: u64 },
    RootView { gfx: bool, kind: &'static str, index: u32, va: u64 },
    RootConsts { gfx: bool, index: u32, offset: u32, values: Vec<u32> },
    Topology(u32),
    Viewports(Vec<[f32; 6]>),
    Scissors(Vec<[i32; 4]>),
    VertexBuffers { start: u32, views: Vec<(u64, u32, u32)> },
    IndexBuffer(u64, u32, u32),
    RenderTargets { rtvs: Vec<u64>, single_range: bool, dsv: Option<u64> },
    ClearRtv { rtv: u64, rgba: Option<[f32; 4]>, rects: u32 },
    ClearDsv { dsv: u64, flags: u32, depth: f32, stencil: u8 },
    Draw { indexed: bool, args: [i64; 5] },
    Dispatch([u32; 3]),
    CopyBuffer { dst: usize, dst_off: u64, src: usize, src_off: u64, bytes: u64 },
}

#[derive(Default)]
struct ListState {
    events: Vec<Value>,
    pso: usize,
    gfx_rs: usize,
    cmp_rs: usize,
    heaps: Vec<usize>,
    topology: u32,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[i32; 4]>,
    vbs: BTreeMap<u32, (u64, u32, u32)>,
    ib: Option<(u64, u32, u32)>,
    rtvs: Vec<u64>,
    dsv: Option<u64>,
    gfx_root: BTreeMap<u32, Value>,
    cmp_root: BTreeMap<u32, Value>,
}

#[derive(Default)]
struct State {
    present_index: u64,
    frames: Vec<Value>,
    frame_events: Vec<Value>,
    lists: HashMap<usize, ListState>,
    /// Descriptor heaps: `(start, bytes, heap type, count, increment)`.
    heaps: Vec<(u64, u64, u32, u32, u32)>,
    /// Last writer of each descriptor slot, by CPU/GPU handle.
    descriptors: HashMap<u64, Value>,
    rootsig_by_blob: HashMap<usize, Value>,
    rootsigs: HashMap<usize, Value>,
    psos: HashMap<usize, Value>,
    used_psos: BTreeSet<usize>,
    used_rootsigs: BTreeSet<usize>,
    xg_copies: Vec<Value>,
    /// Descriptor writes / copies the device saw since the last present.
    frame_descriptor_events: Vec<Value>,
    /// Texture scan cache for the current frame, by address.
    scans: HashMap<u64, Value>,
}

pub(crate) struct Trace {
    path: PathBuf,
    first_frames: u64,
    late_frame: Option<u64>,
    done: AtomicBool,
    st: Mutex<State>,
}

impl Trace {
    fn from_env() -> Option<Trace> {
        let path = PathBuf::from(std::env::var_os("HAMLET_TRACE_DRAWS").filter(|p| !p.is_empty())?);
        let num = |name: &str| std::env::var(name).ok().and_then(|s| s.trim().parse::<u64>().ok());
        eprintln!("[hamlet-d3d12x] draw trace on -> {}", path.display());
        Some(Trace {
            path,
            first_frames: num("HAMLET_TRACE_FRAMES").unwrap_or(8).max(1),
            late_frame: num("HAMLET_TRACE_LATE").filter(|&n| n > 0),
            done: AtomicBool::new(false),
            st: Mutex::new(State::default()),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn wants(&self, frame: u64) -> bool {
        frame < self.first_frames || self.late_frame == Some(frame)
    }

    fn last_wanted(&self) -> u64 {
        self.late_frame.unwrap_or(0).max(self.first_frames - 1)
    }

    // -----------------------------------------------------------------------------------------
    // Call stream
    // -----------------------------------------------------------------------------------------

    /// Every `rec()` on a command list or queue lands here, in call order.
    pub(crate) fn call(&self, o: &ProxyObject, method: &str) {
        let this = o as *const ProxyObject as usize;
        let mut st = self.lock();
        match o.iface {
            iface::COMMAND_LIST => {
                let l = st.lists.entry(this).or_default();
                if l.events.len() < MAX_LIST_EVENTS {
                    l.events.push(json!({ "m": method }));
                }
            }
            iface::COMMAND_QUEUE => {
                let frame = st.present_index;
                if self.wants(frame) {
                    st.frame_events.push(json!({ "queue": px(this), "m": method }));
                }
            }
            _ => {}
        }
    }

    /// Integer register arguments of a log-only slot (`rdx`, `r8`, `r9`), attached to the
    /// event `rec()` just pushed, plus the bytes behind the first one when it is a pointer.
    pub(crate) fn named_args(&self, o: &ProxyObject, args: [usize; 3]) {
        if o.iface != iface::COMMAND_LIST {
            return;
        }
        let v = json!({ "regs": [px(args[0]), px(args[1]), px(args[2])], "at_rdx": mem_hex(args[0], 32) });
        self.amend(o as *const ProxyObject as usize, v);
    }

    fn amend(&self, list: usize, args: Value) {
        if let Some(Value::Object(m)) = self.lock().lists.get_mut(&list).and_then(|l| l.events.last_mut()) {
            m.insert("a".into(), args);
        }
    }

    /// A typed command-list call: updates the tracked state and attaches arguments to the
    /// event `rec()` just pushed. Draws also attach a snapshot of everything bound.
    pub(crate) fn cmd(&self, rt: &D3D12XRuntime, list: usize, c: Cmd) {
        let mut guard = self.lock();
        let st = &mut *guard;
        let frame = st.present_index;
        let l = st.lists.entry(list).or_default();
        let args = match c {
            Cmd::Reset { pso } => {
                let events = std::mem::take(&mut l.events);
                *l = ListState { events, pso, ..Default::default() };
                json!({ "initial_pso": px(pso) })
            }
            Cmd::SetPso(p) => {
                l.pso = p;
                json!({ "pso": px(p) })
            }
            Cmd::RootSig { gfx, ptr } => {
                if gfx {
                    l.gfx_rs = ptr;
                    l.gfx_root.clear();
                } else {
                    l.cmp_rs = ptr;
                    l.cmp_root.clear();
                }
                json!({ "root_signature": px(ptr) })
            }
            Cmd::Heaps(h) => {
                let v = json!({ "heaps": h.iter().map(|&p| px(p)).collect::<Vec<_>>() });
                l.heaps = h;
                v
            }
            Cmd::RootTable { gfx, index, handle } => {
                let v = json!({ "kind": "table", "handle": px(handle as usize) });
                if gfx { &mut l.gfx_root } else { &mut l.cmp_root }.insert(index, v.clone());
                json!({ "index": index, "arg": v })
            }
            Cmd::RootView { gfx, kind, index, va } => {
                let v = json!({ "kind": kind, "va": px(va as usize) });
                if gfx { &mut l.gfx_root } else { &mut l.cmp_root }.insert(index, v.clone());
                json!({ "index": index, "arg": v })
            }
            Cmd::RootConsts { gfx, index, offset, values } => {
                let v = json!({ "kind": "constants", "offset": offset, "values": values });
                if gfx { &mut l.gfx_root } else { &mut l.cmp_root }.insert(index, v.clone());
                json!({ "index": index, "arg": v })
            }
            Cmd::Topology(t) => {
                l.topology = t;
                json!({ "topology": t })
            }
            Cmd::Viewports(v) => {
                let j = json!({ "viewports": v });
                l.viewports = v;
                j
            }
            Cmd::Scissors(v) => {
                let j = json!({ "scissors": v });
                l.scissors = v;
                j
            }
            Cmd::VertexBuffers { start, views } => {
                for (i, v) in views.iter().enumerate() {
                    l.vbs.insert(start + i as u32, *v);
                }
                json!({ "start_slot": start, "views": views.iter().map(|v| vb_json(rt, *v)).collect::<Vec<_>>() })
            }
            Cmd::IndexBuffer(loc, size, format) => {
                l.ib = (loc != 0).then_some((loc, size, format));
                json!({ "buffer_location": px(loc as usize), "size_in_bytes": size, "format": format })
            }
            Cmd::RenderTargets { rtvs, single_range, dsv } => {
                let j = json!({
                    "rtvs": rtvs.iter().map(|&h| view_json(rt, h)).collect::<Vec<_>>(),
                    "single_range": single_range,
                    "dsv": dsv.map(|h| view_json(rt, h)),
                });
                l.rtvs = rtvs;
                l.dsv = dsv;
                j
            }
            Cmd::ClearRtv { rtv, rgba, rects } => json!({ "rtv": view_json(rt, rtv), "rgba": rgba, "rects": rects }),
            Cmd::ClearDsv { dsv, flags, depth, stencil } => {
                json!({ "dsv": view_json(rt, dsv), "flags": flags, "depth": depth, "stencil": stencil })
            }
            Cmd::Dispatch(d) => json!({ "groups": d, "pso": px(l.pso), "root_signature": px(l.cmp_rs) }),
            Cmd::CopyBuffer { dst, dst_off, src, src_off, bytes } => {
                json!({ "dst": px(dst), "dst_off": dst_off, "src": px(src), "src_off": src_off, "bytes": bytes })
            }
            Cmd::Draw { indexed, args } => {
                let (pso, rs) = (l.pso, l.gfx_rs);
                let snapshot = draw_snapshot(rt, l, &st.heaps, &st.descriptors, &mut st.scans);
                if self.wants(frame) {
                    st.used_psos.insert(pso);
                    st.used_rootsigs.insert(rs);
                }
                let names: [&str; 5] = if indexed {
                    ["index_count", "instance_count", "start_index", "base_vertex", "start_instance"]
                } else {
                    ["vertex_count", "instance_count", "start_vertex", "start_instance", "_"]
                };
                let mut m = Map::new();
                for (n, a) in names.iter().zip(args).filter(|(n, _)| **n != "_") {
                    m.insert((*n).into(), json!(a));
                }
                m.insert("state".into(), snapshot);
                Value::Object(m)
            }
        };
        if let Some(Value::Object(m)) = st.lists.get_mut(&list).and_then(|l| l.events.last_mut()) {
            m.insert("a".into(), args);
        }
    }

    /// `ExecuteCommandLists`: the lists' recorded events join the frame in execution order.
    pub(crate) fn execute(&self, queue: usize, lists: &[usize]) {
        let mut st = self.lock();
        let keep = self.wants(st.present_index);
        for &l in lists {
            let events = st.lists.get_mut(&l).map(|s| std::mem::take(&mut s.events)).unwrap_or_default();
            if keep {
                st.frame_events.push(json!({ "queue": px(queue), "executed_list": px(l), "events": events }));
            }
        }
    }

    /// `PresentX`: closes the frame. `planes` / `params` are the raw argument pointers.
    pub(crate) fn present(&self, rt: &D3D12XRuntime, plane_count: u32, planes: usize, params: usize) {
        /// `sizeof(D3D12XBOX_PRESENT_PLANE_PARAMETERS)` on x64.
        const PLANE_BYTES: usize = 72;
        let index = {
            let mut st = self.lock();
            let index = st.present_index;
            st.present_index += 1;
            st.scans.clear();
            let events = std::mem::take(&mut st.frame_events);
            let mut descriptor_events = std::mem::take(&mut st.frame_descriptor_events);
            if self.wants(index) {
                // What each buffer view written this frame points at, as it reads now that
                // the frame's command lists have been executed.
                for e in &mut descriptor_events {
                    let location = e
                        .get("write")
                        .and_then(|w| w.get("location"))
                        .and_then(Value::as_str)
                        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
                    if let (Value::Object(m), Some(va)) = (e, location) {
                        m.insert("memory_at_present".into(), va_json(rt, va, ROOT_MEMORY_BYTES));
                    }
                }
                let mut plane_list = Vec::new();
                for i in 0..plane_count.min(4) as usize {
                    let base = planes + i * PLANE_BYTES;
                    let Some(raw) = sys::try_read(base, PLANE_BYTES) else {
                        plane_list.push(json!({ "unreadable": px(base) }));
                        continue;
                    };
                    let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
                    let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
                    let count = u32_at(8).min(8) as usize;
                    let resources: Vec<Value> = sys::try_read(u64_at(16) as usize, count * 8)
                        .map(|b| {
                            b.chunks_exact(8)
                                .map(|c| resource_json(rt, u64::from_le_bytes(c.try_into().unwrap()) as usize))
                                .collect()
                        })
                        .unwrap_or_default();
                    plane_list.push(json!({
                        "raw": hex(&raw),
                        "token": u64_at(0),
                        "resource_count": u32_at(8),
                        "resources": resources,
                        "src_view_rects": mem_hex(u64_at(24) as usize, count * 16),
                        "dest_placement_base": mem_hex(u64_at(32) as usize, 16),
                        "color_space": u32_at(40),
                        "scale_filter": u32_at(44),
                        "extended_desc_count": u32_at(48),
                        "flags": u32_at(64),
                    }));
                }
                st.frames.push(json!({
                    "index": index,
                    "present": { "plane_count": plane_count, "planes": plane_list, "present_parameters": mem_hex(params, 32) },
                    "events": events,
                    "descriptor_events": descriptor_events,
                }));
            }
            index
        };
        if index == self.first_frames - 1 || index >= self.last_wanted() {
            self.write();
        }
        if index >= self.last_wanted() {
            self.done.store(true, Ordering::Relaxed);
            *self.lock() = State::default();
        }
    }

    // -----------------------------------------------------------------------------------------
    // Creation records
    // -----------------------------------------------------------------------------------------

    pub(crate) fn heap(&self, start: u64, desc: &DescriptorHeapDesc, increment: u32) {
        let bytes = desc.num_descriptors.max(1) as u64 * increment as u64;
        self.lock().heaps.push((start, bytes, desc.heap_type, desc.num_descriptors, increment));
    }

    /// A view / sampler creation call wrote descriptor slot `dest`.
    pub(crate) fn descriptor(&self, dest: u64, origin: Value) {
        let mut st = self.lock();
        if self.wants(st.present_index) && st.frame_descriptor_events.len() < MAX_FRAME_DESCRIPTOR_EVENTS {
            st.frame_descriptor_events.push(json!({ "dest": px(dest as usize), "write": origin }));
        }
        st.descriptors.insert(dest, origin);
    }

    /// Descriptor copies carry the origin of each slot along.
    pub(crate) fn copy_descriptors(&self, dst: u64, src: u64, count: u32, increment: u32) {
        let mut st = self.lock();
        if self.wants(st.present_index) && st.frame_descriptor_events.len() < MAX_FRAME_DESCRIPTOR_EVENTS {
            let source = st.descriptors.get(&src).cloned();
            st.frame_descriptor_events.push(json!({
                "dest": px(dst as usize), "copy_from": px(src as usize), "count": count, "increment": increment,
                "first_source_origin": source,
            }));
        }
        for i in 0..count as u64 {
            let (d, s) = (dst + i * increment as u64, src + i * increment as u64);
            match st.descriptors.get(&s).cloned() {
                Some(mut v) => {
                    if let Value::Object(m) = &mut v {
                        m.insert("copied_from".into(), json!(px(s as usize)));
                    }
                    st.descriptors.insert(d, v);
                }
                None => {
                    st.descriptors.remove(&d);
                }
            }
        }
    }

    /// `D3D12Serialize[Versioned]RootSignature` produced `blob` from this raw desc.
    pub(crate) fn rootsig_serialized(&self, blob: usize, desc: Value) {
        self.lock().rootsig_by_blob.insert(blob, desc);
    }

    /// `CreateRootSignature(blob)` made `root_signature`.
    pub(crate) fn rootsig_created(&self, root_signature: usize, blob: usize, blob_len: usize) {
        let mut st = self.lock();
        let desc = st.rootsig_by_blob.get(&blob).cloned().unwrap_or(Value::Null);
        st.rootsigs.insert(root_signature, json!({ "blob": mem_hex(blob, blob_len.min(4096)), "desc": desc }));
    }

    pub(crate) fn pso(&self, pso: usize, record: Value) {
        self.lock().psos.insert(pso, record);
    }

    /// `XGTextureAddressComputer::CopyIntoSubresource` on a computer built from `desc`.
    pub(crate) fn xg_copy_into_subresource(
        &self,
        desc: &ResourceDesc,
        tiled_base: usize,
        subresource: u32,
        linear: usize,
        row_pitch: u32,
        slice_pitch: u32,
    ) {
        let mut st = self.lock();
        if st.xg_copies.len() < 4096 {
            let at_present = st.present_index;
            st.xg_copies.push(json!({
                "at_present": at_present,
                "desc": resource_desc_json(desc),
                "tiled_base": px(tiled_base),
                "subresource": subresource,
                "linear": px(linear),
                "row_pitch": row_pitch,
                "slice_pitch": slice_pitch,
                "linear_head": mem_hex(linear, 64),
            }));
        }
    }

    // -----------------------------------------------------------------------------------------
    // Output
    // -----------------------------------------------------------------------------------------

    fn write(&self) {
        let st = self.lock();
        if st.frames.is_empty() {
            return;
        }
        // Pipelines the recorded draws used, plus the sources of derived ones.
        let mut psos = Map::new();
        let mut rootsig_ptrs = st.used_rootsigs.clone();
        let mut todo: Vec<usize> = st.used_psos.iter().copied().collect();
        while let Some(p) = todo.pop() {
            let key = px(p);
            if p == 0 || psos.contains_key(&key) {
                continue;
            }
            let rec = st.psos.get(&p).cloned().unwrap_or(Value::Null);
            let ptr_field = |name: &str| {
                rec.get(name).and_then(Value::as_str).and_then(|s| usize::from_str_radix(s.trim_start_matches("0x"), 16).ok())
            };
            todo.extend(ptr_field("source"));
            rootsig_ptrs.extend(ptr_field("root_signature"));
            psos.insert(key, rec);
        }
        let rootsigs: Map<String, Value> = rootsig_ptrs
            .iter()
            .filter(|&&p| p != 0)
            .map(|&p| (px(p), st.rootsigs.get(&p).cloned().unwrap_or(Value::Null)))
            .collect();
        let heaps: Vec<Value> = st
            .heaps
            .iter()
            .map(|&(start, bytes, ty, n, inc)| json!({ "start": px(start as usize), "bytes": bytes, "type": ty, "count": n, "increment": inc }))
            .collect();
        let out = json!({
            "schema": "hamlet-draw-trace/1",
            "presents_seen": st.present_index,
            "frames": st.frames,
            "pipeline_states": psos,
            "root_signatures": rootsigs,
            "descriptor_heaps": heaps,
            "xg_copy_into_subresource": st.xg_copies,
            "counts": {
                "pipeline_states": st.psos.len(),
                "root_signatures": st.rootsigs.len(),
                "descriptors_tracked": st.descriptors.len(),
            },
        });
        drop(st);
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&self.path, serde_json::to_string(&out).unwrap_or_default()) {
            eprintln!("[hamlet-d3d12x] draw trace write failed: {e}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Snapshot helpers
// ---------------------------------------------------------------------------------------------

/// The live resource whose backing contains `va`, as `(proxy, offset)`.
fn resource_at(rt: &D3D12XRuntime, va: u64) -> Option<(usize, u64)> {
    rt.reg.live_of(iface::RESOURCE).into_iter().find_map(|p| {
        let r = rt.resource_state(p as *mut std::ffi::c_void)?;
        (va >= r.gpu_va && va < r.gpu_va.saturating_add(r.size.max(1))).then(|| (p, va - r.gpu_va))
    })
}

fn resource_json(rt: &D3D12XRuntime, ptr: usize) -> Value {
    match rt.resource_state(ptr as *mut std::ffi::c_void) {
        Some(r) => json!({
            "resource": px(ptr),
            "gpu_va": px(r.gpu_va as usize),
            "size": r.size,
            "desc": resource_desc_json(&r.desc.base()),
            "backing": match r.backing {
                Backing::Owned(_) => "committed",
                Backing::Placed { .. } => "placed_in_heap",
                Backing::PlacedExternal { .. } => "placed_at_address",
                Backing::Reserved => "reserved",
            },
            "heap_type": r.heap_props.heap_type,
            "initial_state": r.initial_state,
        }),
        None => json!({ "resource": px(ptr), "live": false }),
    }
}

/// Which resource a GPU virtual address falls in, and the first bytes there.
fn va_json(rt: &D3D12XRuntime, va: u64, head: usize) -> Value {
    let owner = resource_at(rt, va).map(|(p, off)| {
        let mut v = resource_json(rt, p);
        if let Value::Object(m) = &mut v {
            m.insert("offset".into(), json!(off));
        }
        v
    });
    json!({ "va": px(va as usize), "in_resource": owner, "head": mem_hex(va as usize, head) })
}

fn vb_json(rt: &D3D12XRuntime, (loc, size, stride): (u64, u32, u32)) -> Value {
    let mut v = va_json(rt, loc, VERTEX_HEAD_BYTES);
    if let Value::Object(m) = &mut v {
        m.insert("size_in_bytes".into(), json!(size));
        m.insert("stride_in_bytes".into(), json!(stride));
    }
    v
}

/// Decode the RTV / DSV record this runtime stored at a descriptor handle.
fn view_json(rt: &D3D12XRuntime, handle: u64) -> Value {
    let rec = sys::try_read(handle as usize, 32).filter(|_| rt.reg.descriptor_range_valid(handle as usize, 32));
    let Some(b) = rec else {
        return json!({ "handle": px(handle as usize), "record": Value::Null });
    };
    let tag = u32::from_le_bytes(b[0..4].try_into().unwrap());
    let format = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let res = u64::from_le_bytes(b[24..32].try_into().unwrap()) as usize;
    json!({ "handle": px(handle as usize), "tag": tag, "view_format": format, "target": resource_json(rt, res) })
}

/// Size, first bytes and non-zero byte count of the memory at `va` (at most [`MAX_SCAN`]).
fn scan_json(scans: &mut HashMap<u64, Value>, va: u64, len: u64) -> Value {
    if let Some(v) = scans.get(&va) {
        return v.clone();
    }
    let want = (len as usize).min(MAX_SCAN);
    let (mut scanned, mut nonzero) = (0usize, 0u64);
    while scanned < want {
        let n = (want - scanned).min(1 << 20);
        let Some(b) = sys::try_read(va as usize + scanned, n) else { break };
        nonzero += b.iter().filter(|&&x| x != 0).count() as u64;
        scanned += n;
    }
    let v = json!({ "bytes": len, "scanned": scanned, "nonzero": nonzero, "head": mem_hex(va as usize, 64) });
    scans.insert(va, v.clone());
    v
}

/// Add a content scan to a descriptor origin that names texture or buffer memory.
fn with_content(rt: &D3D12XRuntime, scans: &mut HashMap<u64, Value>, origin: &Value) -> Value {
    let mut out = origin.clone();
    let ptr_of = |name: &str| {
        origin.get(name).and_then(Value::as_str).and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    };
    let content = if let Some(res) = ptr_of("resource") {
        rt.resource_state(res as usize as *mut std::ffi::c_void).map(|r| {
            let mut v = resource_json(rt, res as usize);
            if let (Value::Object(m), Some((p, len))) = (&mut v, r.backing.cpu()) {
                m.insert("content".into(), scan_json(scans, p as u64, (len as u64).min(r.size)));
            }
            v
        })
    } else if let Some(va) = ptr_of("location") {
        let len = origin.get("bytes").and_then(Value::as_u64).unwrap_or(4096);
        Some(json!({ "in_resource": resource_at(rt, va).map(|(p, off)| json!({ "resource": px(p), "offset": off })),
                     "content": scan_json(scans, va, len) }))
    } else {
        None
    };
    if let (Value::Object(m), Some(c)) = (&mut out, content) {
        m.insert("bound".into(), c);
    }
    out
}

fn root_json(
    rt: &D3D12XRuntime,
    root: &BTreeMap<u32, Value>,
    heaps: &[(u64, u64, u32, u32, u32)],
    descriptors: &HashMap<u64, Value>,
    scans: &mut HashMap<u64, Value>,
) -> Value {
    let mut out = Map::new();
    for (index, arg) in root {
        let mut v = arg.clone();
        let handle = arg.get("handle").and_then(Value::as_str).and_then(|s| u64::from_str_radix(&s[2..], 16).ok());
        let va = arg.get("va").and_then(Value::as_str).and_then(|s| u64::from_str_radix(&s[2..], 16).ok());
        if let (Value::Object(m), Some(h)) = (&mut v, handle) {
            if let Some(&(start, bytes, ty, count, inc)) = heaps.iter().find(|x| h >= x.0 && h < x.0 + x.1) {
                let first = (h - start) / inc as u64;
                m.insert("heap".into(), json!({ "start": px(start as usize), "type": ty, "count": count, "increment": inc, "first_slot": first }));
                let n = ((start + bytes - h) / inc as u64).min(MAX_TABLE_SLOTS as u64);
                let slots: Vec<Value> = (0..n)
                    .map(|i| {
                        let a = h + i * inc as u64;
                        json!({
                            "slot": i,
                            "raw": mem_hex(a as usize, inc as usize),
                            "origin": descriptors.get(&a).map(|o| with_content(rt, scans, o)),
                        })
                    })
                    .collect();
                m.insert("slots".into(), Value::Array(slots));
            } else {
                // The table lives outside every descriptor heap: the title copied 32-byte
                // slots into its own GPU-visible memory. A slot that came from one of this
                // runtime's heaps still holds the `DescriptorRecord` written there.
                m.insert("memory".into(), va_json(rt, h, 0));
                let slots: Vec<Value> = sys::try_read(h as usize, FOREIGN_TABLE_SLOTS * 32)
                    .unwrap_or_default()
                    .chunks_exact(32)
                    .map(|c| {
                        let u32_at = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap());
                        let u64_at = |o: usize| u64::from_le_bytes(c[o..o + 8].try_into().unwrap());
                        let record = (1..=6).contains(&u32_at(0)).then(|| {
                            json!({
                                "tag": u32_at(0),
                                "format": u32_at(4),
                                "gpu_va": px(u64_at(8) as usize),
                                "size": u64_at(16),
                                "resource": resource_json(rt, u64_at(24) as usize),
                                "memory": va_json(rt, u64_at(8), ROOT_MEMORY_BYTES),
                            })
                        });
                        json!({ "raw": hex(c), "record": record })
                    })
                    .collect();
                m.insert("foreign_table_slots".into(), Value::Array(slots));
            }
        }
        if let (Value::Object(m), Some(va)) = (&mut v, va) {
            m.insert("memory".into(), va_json(rt, va, ROOT_MEMORY_BYTES));
        }
        out.insert(index.to_string(), v);
    }
    Value::Object(out)
}

fn draw_snapshot(
    rt: &D3D12XRuntime,
    l: &ListState,
    heaps: &[(u64, u64, u32, u32, u32)],
    descriptors: &HashMap<u64, Value>,
    scans: &mut HashMap<u64, Value>,
) -> Value {
    let heap_list: Vec<Value> = l
        .heaps
        .iter()
        .map(|&p| match rt.proxy_of(p as *const std::ffi::c_void, iface::DESCRIPTOR_HEAP).map(|o| &o.state) {
            Some(ProxyState::DescriptorHeap(d)) => {
                json!({ "heap": px(p), "start": px(d.mem.ptr() as usize), "type": d.desc.heap_type, "count": d.desc.num_descriptors })
            }
            _ => json!({ "heap": px(p), "live": false }),
        })
        .collect();
    json!({
        "pso": px(l.pso),
        "root_signature": px(l.gfx_rs),
        "topology": l.topology,
        "viewports": l.viewports,
        "scissors": l.scissors,
        "render_targets": l.rtvs.iter().map(|&h| view_json(rt, h)).collect::<Vec<_>>(),
        "depth_stencil": l.dsv.map(|h| view_json(rt, h)),
        "descriptor_heaps": heap_list,
        "vertex_buffers": l.vbs.iter().map(|(slot, v)| {
            let mut j = vb_json(rt, *v);
            if let Value::Object(m) = &mut j {
                m.insert("slot".into(), json!(slot));
            }
            j
        }).collect::<Vec<_>>(),
        "index_buffer": l.ib.map(|(loc, size, format)| {
            let mut j = va_json(rt, loc, VERTEX_HEAD_BYTES);
            if let Value::Object(m) = &mut j {
                m.insert("size_in_bytes".into(), json!(size));
                m.insert("format".into(), json!(format));
            }
            j
        }),
        "root_arguments": root_json(rt, &l.gfx_root, heaps, descriptors, scans),
    })
}

/// JSON for one `D3D12XBOX_DESERIALIZE_SHADER`: code hash and size, raw metadata.
fn shader_json(s: &DeserializeShaderX) -> Value {
    let hash = sys::try_read(s.p_gpu_instructions as usize, s.gpu_instructions_size.min(crate::pso::MAX_SHADER_BYTES))
        .map(|b| format!("{:016x}", hamlet_pe::dxbc::fnv1a_64(&b)));
    json!({
        "code_hash": hash,
        "code_bytes": s.gpu_instructions_size,
        "meta": blob_json(s.p_meta_data as usize, s.meta_data_size),
    })
}

fn blob_json(ptr: usize, len: usize) -> Value {
    json!({ "bytes": len, "data": mem_hex(ptr, len) })
}

/// Raw dump of a root-signature desc: the parameter array, each table's range array and
/// the static samplers, as hex. Version 1 is `D3D12_ROOT_SIGNATURE_DESC` (20-byte ranges),
/// version 2 `D3D12_ROOT_SIGNATURE_DESC1` (24-byte ranges); parameters are 32 bytes in both.
pub(crate) fn root_signature_desc_json(version: u32, d: &RootSignatureDescPrefix) -> Value {
    const PARAM_BYTES: usize = 32;
    const SAMPLER_BYTES: usize = 52;
    let range_bytes = if version <= 1 { 20 } else { 24 };
    let np = d.num_parameters.min(128) as usize;
    let params = sys::try_read(d.p_parameters as usize, np * PARAM_BYTES).unwrap_or_default();
    let ranges: Vec<Value> = params
        .chunks_exact(PARAM_BYTES)
        .map(|p| {
            let ty = u32::from_le_bytes(p[0..4].try_into().unwrap());
            let n = u32::from_le_bytes(p[8..12].try_into().unwrap()).min(64) as usize;
            let ptr = u64::from_le_bytes(p[16..24].try_into().unwrap()) as usize;
            if ty == 0 { mem_hex(ptr, n * range_bytes) } else { Value::Null }
        })
        .collect();
    json!({
        "version": version,
        "num_parameters": d.num_parameters,
        "num_static_samplers": d.num_static_samplers,
        "flags": d.flags,
        "range_bytes": range_bytes,
        "parameters": hex(&params),
        "table_ranges": ranges,
        "static_samplers": mem_hex(d.p_static_samplers as usize, d.num_static_samplers.min(64) as usize * SAMPLER_BYTES),
    })
}

fn stages_json(stages: &[(CapturedStage, u64)]) -> Value {
    stages.iter().map(|(s, h)| json!({ "stage": format!("{s:?}"), "code_hash": format!("{h:016x}") })).collect()
}

// Creation hooks called by the device (one line each at the call site).
impl Trace {
    /// A view-creation call: `desc` is the raw view desc pointer (may be null).
    pub(crate) fn view(&self, dest: u64, kind: &str, resource: usize, desc: usize, desc_len: usize) {
        self.descriptor(dest, json!({ "kind": kind, "resource": px(resource), "desc": mem_hex(desc, desc_len) }));
    }

    pub(crate) fn constant_buffer_view(&self, dest: u64, location: u64, bytes: u64) {
        self.descriptor(dest, json!({ "kind": "cbv", "location": px(location as usize), "bytes": bytes }));
    }

    /// `CreateSampler` / `CreateSampler2` / `CreateSamplerX` (the kind names which).
    pub(crate) fn sampler(&self, dest: u64, kind: &str, desc: usize, desc_len: usize) {
        self.descriptor(dest, json!({ "kind": kind, "desc": mem_hex(desc, desc_len) }));
    }

    /// `CreatePlacedRawShaderResourceViewX(pResourceDesc, pDesc, DestDescriptor)`.
    pub(crate) fn placed_raw_srv(&self, dest: u64, resource_desc: usize, desc: usize) {
        /// `sizeof(D3D12XBOX_SHADER_RESOURCE_VIEW_DESC)` and the offset of `ResourceLocation`.
        const DESC_BYTES: usize = 64;
        const LOCATION_AT: usize = 40;
        let rd = sys::try_read(resource_desc, std::mem::size_of::<ResourceDesc>())
            .map(|b| unsafe { (b.as_ptr() as *const ResourceDesc).read_unaligned() });
        let location = sys::try_read(desc + LOCATION_AT, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
        self.descriptor(
            dest,
            json!({
                "kind": "placed_raw_srv",
                "resource_desc": rd.as_ref().map(resource_desc_json),
                "desc": mem_hex(desc, DESC_BYTES),
                "location": location.map(|v| px(v as usize)),
                "bytes": rd.map(|d| crate::resource::allocation_info(&d).size_in_bytes),
            }),
        );
    }

    pub(crate) fn pso_plain(&self, pso: usize, kind: &str, root_signature: usize, stages: &[(CapturedStage, u64)]) {
        self.pso(pso, json!({ "kind": kind, "root_signature": px(root_signature), "stages": stages_json(stages) }));
    }

    /// `CreatePipelineState`: the raw subobject stream is kept.
    pub(crate) fn pso_stream(&self, pso: usize, root_signature: usize, stages: &[(CapturedStage, u64)], stream: usize, len: usize) {
        self.pso(
            pso,
            json!({
                "kind": "CreatePipelineState",
                "root_signature": px(root_signature),
                "stages": stages_json(stages),
                "stream": blob_json(stream, len),
            }),
        );
    }

    pub(crate) fn pso_deserialized_graphics(&self, pso: usize, d: &DeserializeGraphicsPsoX) {
        self.pso(
            pso,
            json!({
                "kind": "DeserializeGraphicsPipelineStateX",
                "root_signature": px(d.p_root_signature as usize),
                "packet": blob_json(d.p_packet as usize, d.packet_size),
                "metadata": blob_json(d.p_meta_data as usize, d.meta_data_size),
                "ps": shader_json(&d.ps), "vs": shader_json(&d.vs), "gs": shader_json(&d.gs),
                "es": shader_json(&d.es), "hs": shader_json(&d.hs), "ls": shader_json(&d.ls),
                "fs": shader_json(&d.fs),
            }),
        );
    }

    pub(crate) fn pso_deserialized_compute(&self, pso: usize, d: &DeserializeComputePsoX) {
        self.pso(
            pso,
            json!({
                "kind": "DeserializeComputePipelineStateX",
                "root_signature": px(d.p_root_signature as usize),
                "packet": blob_json(d.p_packet as usize, d.packet_size),
                "metadata": blob_json(d.p_meta_data as usize, d.meta_data_size),
                "cs": shader_json(&d.cs),
            }),
        );
    }

    /// `CreateDerived{Graphics,Compute}PipelineStateX`: `descs` is the raw desc array.
    pub(crate) fn pso_derived(&self, pso: usize, kind: &str, source: usize, num_descs: u32, descs: usize, desc_bytes: usize) {
        self.pso(
            pso,
            json!({
                "kind": kind,
                "source": px(source),
                "num_descs": num_descs,
                "desc_bytes": desc_bytes,
                "descs": mem_hex(descs, num_descs.min(16) as usize * desc_bytes),
            }),
        );
    }
}
