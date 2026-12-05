//! Vertex fetch for native vertex shaders that call a runtime-built fetch subroutine
//! (m6 p3j, `m6_pixel_dpp_and_swappc_spec.md` section 3).
//!
//! Some `Stream(Graphics)` pipelines carry an FSSM vertex shader whose first real instruction
//! is `s_swappc_b64 s[4:5], s[4:5]`: a call into a fetch subroutine that the console runtime
//! builds from the pipeline's input layout. The subroutine loads every input element into
//! VGPRs `v4 + 4 * r` (r = the element's register in the container's input signature) and
//! returns. Hamlet has no such subroutine, so the call is replaced in the machine code by an
//! equivalent inline fetch written in RDNA 2 instructions the compiler already handles:
//!
//! ```text
//! s_load_dwordx4 s[T+4k:T+4k+3], s[0:1], 16 * slot     ; vertex-buffer descriptor of the slot
//! s_waitcnt lgkmcnt(0)
//! v_add_nc_u32 v255, s2, v0                            ; vertex index + base vertex
//! tbuffer_load_format_xyzw v[4+4r:7+4r], v255, s[T+4k:..], 0 format:F idxen offset:o
//! ```
//!
//! The vertex-buffer block in `s[0:1]` holds native 16-byte descriptors (`gpu::vb_entry`:
//! base | stride << 48, record count), so the typed load gets the base, stride and range check
//! from it. Replacing the call keeps the compiler (`hamlet-rdna`, `hamlet-ir`, `hamlet-spv`)
//! unchanged, so the compiler id and the warm SPIR-V cache stay valid.

use hamlet_rdna::{Inst, MtbufOp, Operand, ScalarAlu1Op, ScalarDst, SmemOp, VectorAlu1Op, VectorAlu2Op};

/// One `D3D12_INPUT_ELEMENT_DESC` (byte offset resolved).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElement {
    pub semantic: String,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

/// One input-signature entry of a DXBC container (`ISG1` / `ISGN`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigElement {
    pub semantic: String,
    pub index: u32,
    pub system_value: u32,
    pub register: u32,
    pub mask: u8,
}

/// `D3D12_APPEND_ALIGNED_ELEMENT`.
pub const APPEND_ALIGNED: u32 = 0xFFFF_FFFF;
/// Size of `D3D12_INPUT_ELEMENT_DESC` on x64.
pub const INPUT_ELEMENT_BYTES: usize = 32;
/// Scratch registers of the inline fetch (above anything the fetch-calling shaders use; checked).
const IDX_VGPR: u8 = 255;
const INST_VGPR: u8 = 254;
const TMP_VGPR: u8 = 253;
const SGPR_TOP: u8 = 104;
/// First attribute VGPR of the fetch convention.
pub const ATTR_VGPR_BASE: u32 = 4;

/// GFX10 buffer format of a DXGI vertex format: `(format, bytes, swap x/z, force w = 1)`.
pub fn dxgi_fetch_format(dxgi: u32) -> Option<(u8, u32, bool, bool)> {
    Some(match dxgi {
        2 => (77, 16, false, false),  // R32G32B32A32_FLOAT
        3 => (75, 16, false, false),  // R32G32B32A32_UINT
        4 => (76, 16, false, false),  // R32G32B32A32_SINT
        6 => (74, 12, false, false),  // R32G32B32_FLOAT
        7 => (72, 12, false, false),  // R32G32B32_UINT
        8 => (73, 12, false, false),  // R32G32B32_SINT
        10 => (71, 8, false, false),  // R16G16B16A16_FLOAT
        11 => (65, 8, false, false),  // R16G16B16A16_UNORM
        12 => (69, 8, false, false),  // R16G16B16A16_UINT
        13 => (66, 8, false, false),  // R16G16B16A16_SNORM
        14 => (70, 8, false, false),  // R16G16B16A16_SINT
        16 => (64, 8, false, false),  // R32G32_FLOAT
        17 => (62, 8, false, false),  // R32G32_UINT
        18 => (63, 8, false, false),  // R32G32_SINT
        24 => (50, 4, false, false),  // R10G10B10A2_UNORM
        25 => (54, 4, false, false),  // R10G10B10A2_UINT
        26 => (36, 4, false, false),  // R11G11B10_FLOAT
        28 | 29 => (56, 4, false, false), // R8G8B8A8_UNORM(_SRGB)
        30 => (60, 4, false, false),  // R8G8B8A8_UINT
        31 => (57, 4, false, false),  // R8G8B8A8_SNORM
        32 => (61, 4, false, false),  // R8G8B8A8_SINT
        34 => (29, 4, false, false),  // R16G16_FLOAT
        35 => (23, 4, false, false),  // R16G16_UNORM
        36 => (27, 4, false, false),  // R16G16_UINT
        37 => (24, 4, false, false),  // R16G16_SNORM
        38 => (28, 4, false, false),  // R16G16_SINT
        41 => (22, 4, false, false),  // R32_FLOAT
        42 => (20, 4, false, false),  // R32_UINT
        43 => (21, 4, false, false),  // R32_SINT
        49 => (14, 2, false, false),  // R8G8_UNORM
        50 => (18, 2, false, false),  // R8G8_UINT
        51 => (15, 2, false, false),  // R8G8_SNORM
        52 => (19, 2, false, false),  // R8G8_SINT
        54 => (13, 2, false, false),  // R16_FLOAT
        56 => (7, 2, false, false),   // R16_UNORM
        57 => (11, 2, false, false),  // R16_UINT
        58 => (8, 2, false, false),   // R16_SNORM
        59 => (12, 2, false, false),  // R16_SINT
        61 => (1, 1, false, false),   // R8_UNORM
        62 => (5, 1, false, false),   // R8_UINT
        63 => (2, 1, false, false),   // R8_SNORM
        64 => (6, 1, false, false),   // R8_SINT
        87 | 91 => (56, 4, true, false), // B8G8R8A8_UNORM(_SRGB)
        88 | 93 => (56, 4, true, true),  // B8G8R8X8_UNORM(_SRGB)
        _ => return None,
    })
}

/// Parse `n` input elements at `p` (resolving `D3D12_APPEND_ALIGNED_ELEMENT` per slot).
///
/// # Safety
/// `p` must be null or readable for `n` elements; their name pointers null or C strings.
pub unsafe fn read_input_layout(p: *const u8, n: u32) -> Option<Vec<InputElement>> {
    if n == 0 || n > 32 || !crate::proxy::plausible_ptr(p) {
        return None;
    }
    let raw = crate::sys::try_read(p as usize, n as usize * INPUT_ELEMENT_BYTES)?;
    let mut next = [0u32; 32];
    let mut out = Vec::with_capacity(n as usize);
    for e in raw.chunks_exact(INPUT_ELEMENT_BYTES) {
        let u = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
        let name_ptr = u64::from_le_bytes(e[0..8].try_into().unwrap()) as usize;
        let semantic = read_c_str(name_ptr)?;
        let (index, format, slot, off, class, rate) = (u(8), u(12), u(16), u(20), u(24), u(28));
        let s = (slot as usize).min(31);
        let offset = if off == APPEND_ALIGNED { next[s] } else { off };
        next[s] = offset + dxgi_fetch_format(format).map_or(0, |f| f.1);
        out.push(InputElement { semantic, index, format, slot, offset, per_instance: class == 1, step_rate: rate });
    }
    Some(out)
}

fn read_c_str(addr: usize) -> Option<String> {
    if addr < 0x10000 {
        return None;
    }
    let b = crate::sys::try_read(addr, 64)?;
    let end = b.iter().position(|&c| c == 0)?;
    String::from_utf8(b[..end].to_vec()).ok()
}

/// Input signature (`ISG1`, else `ISGN`) of a DXBC container.
pub fn input_signature(dxbc: &[u8]) -> Vec<SigElement> {
    use hamlet_pe::dxbc::DxbcContainer;
    let Some(c) = DxbcContainer::parse(dxbc) else { return Vec::new() };
    let (data, stride, v1) = match (c.find_chunk(b"ISG1"), c.find_chunk(b"ISGN")) {
        (Some(ch), _) => (ch.data, 32usize, true),
        (None, Some(ch)) => (ch.data, 24usize, false),
        _ => return Vec::new(),
    };
    let u = |o: usize| data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (Some(count), Some(first)) = (u(0), u(4)) else { return Vec::new() };
    let mut out = Vec::new();
    for i in 0..count.min(64) as usize {
        let base = first as usize + i * stride;
        let e = if v1 { base + 4 } else { base }; // ISG1 starts with a stream index
        let (Some(name_off), Some(index), Some(sysval), Some(register)) = (u(e), u(e + 4), u(e + 8), u(e + 16)) else { break };
        let Some(&mask) = data.get(e + 20) else { break };
        let name = data
            .get(name_off as usize..)
            .and_then(|s| s.iter().position(|&c| c == 0).map(|n| String::from_utf8_lossy(&s[..n]).into_owned()))
            .unwrap_or_default();
        out.push(SigElement { semantic: name, index, system_value: sysval, register, mask });
    }
    out
}

/// Byte offset of the single `s_swappc_b64` of `code`, if the shader calls a fetch subroutine.
pub fn fetch_call_offset(code: &[u8]) -> Option<usize> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let prog = hamlet_rdna::decode_program(&words).ok()?;
    let mut calls = prog.instructions.iter().filter(|i| matches!(i.op, Inst::Sop1 { op: ScalarAlu1Op::SwapPcB64, .. }));
    let first = calls.next()?;
    calls.next().is_none().then_some(first.pc_bytes as usize)
}

/// Replace the fetch call of `code` by an inline fetch of `layout` into the registers of
/// `sig`. Errors name the reason (logged by the caller; the pipeline then stays uncompiled).
pub fn splice_fetch(code: &[u8], layout: &[InputElement], sig: &[SigElement]) -> Result<Vec<u8>, String> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let prog = hamlet_rdna::decode_program(&words).map_err(|e| format!("decode: {e:?}"))?;
    let mut call = None;
    for i in &prog.instructions {
        match i.op {
            Inst::Sop1 { op: ScalarAlu1Op::SwapPcB64, sdst, src0 } => {
                if call.is_some() {
                    return Err("more than one s_swappc_b64".into());
                }
                call = Some((i.pc_bytes as usize, sdst, src0));
            }
            Inst::Sop1 { op: ScalarAlu1Op::GetPcB64 | ScalarAlu1Op::SetPcB64, .. } | Inst::Branch { .. } => {
                return Err(format!("control flow at 0x{:x} would move", i.pc_bytes));
            }
            _ => {}
        }
        let s = format!("{:?}", i.op);
        for r in [IDX_VGPR, INST_VGPR, TMP_VGPR] {
            if s.contains(&format!("Vgpr({r})")) || s.contains(&format!("vdst: {r},")) || s.contains(&format!("vdata: {r},")) {
                return Err(format!("v{r} used at 0x{:x}", i.pc_bytes));
            }
        }
    }
    let (pc, _, _) = call.ok_or("no s_swappc_b64")?;

    // Elements to fetch: every non-system input of the signature, matched by semantic.
    let mut fetch: Vec<(&InputElement, u32)> = Vec::new();
    let mut zero_regs = Vec::new();
    for s in sig.iter().filter(|s| s.system_value == 0 && !s.semantic.to_ascii_uppercase().starts_with("SV_")) {
        match layout.iter().find(|e| e.semantic.eq_ignore_ascii_case(&s.semantic) && e.index == s.index) {
            Some(e) => fetch.push((e, s.register)),
            None => zero_regs.push(s.register),
        }
    }
    if fetch.is_empty() {
        return Err("no input element matches the signature".into());
    }
    let mut slots: Vec<u32> = fetch.iter().map(|(e, _)| e.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    if slots.len() > 8 || slots.iter().any(|&s| s >= crate::gpu::VB_SLOTS as u32) {
        return Err(format!("slots {slots:?} out of range"));
    }
    let sbase = SGPR_TOP - 4 * slots.len() as u8;
    for i in &prog.instructions {
        let s = format!("{:?}", i.op);
        for r in sbase..SGPR_TOP {
            if s.contains(&format!("Sgpr({r})")) || s.contains(&format!("sbase: {r},")) || s.contains(&format!("srsrc: {r},")) {
                return Err(format!("s{r} used at 0x{:x}", i.pc_bytes));
            }
        }
    }
    let desc_of = |slot: u32| sbase + 4 * slots.iter().position(|&s| s == slot).unwrap() as u8;

    let mut ins: Vec<Inst> = Vec::new();
    for (k, &slot) in slots.iter().enumerate() {
        ins.push(Inst::Smem {
            op: SmemOp::LoadDwordx4,
            sdst: ScalarDst::Sgpr(sbase + 4 * k as u8),
            sbase: 0,
            soffset: None,
            offset: (slot * 16) as i32,
            glc: false,
            dlc: false,
        });
    }
    ins.push(Inst::WaitCnt(0xC07F)); // lgkmcnt(0)
    ins.push(Inst::Vop2 { op: VectorAlu2Op::AddNcU32, vdst: IDX_VGPR, src0: Operand::Sgpr(2), vsrc1: 0 });
    let mut inst_rate: Option<u32> = None;
    for (e, reg) in &fetch {
        let (fmt, _, swap, force_w) = dxgi_fetch_format(e.format).ok_or_else(|| format!("format {} of {}{}", e.format, e.semantic, e.index))?;
        if e.offset >= 4096 {
            return Err(format!("offset {} of {}{}", e.offset, e.semantic, e.index));
        }
        let vaddr = if e.per_instance {
            if inst_rate.is_some_and(|r| r != e.step_rate) {
                return Err("two instance step rates".into());
            }
            if inst_rate.is_none() {
                inst_rate = Some(e.step_rate);
                match e.step_rate {
                    0 => ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: INST_VGPR, src0: Operand::InlineInt(0) }),
                    1 => ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: INST_VGPR, src0: Operand::Vgpr(3) }),
                    r => {
                        // floor((i + 0.5) / r): exact for instance indices below 2^22.
                        ins.push(Inst::Vop1 { op: VectorAlu1Op::CvtF32U32, vdst: INST_VGPR, src0: Operand::Vgpr(3) });
                        ins.push(Inst::Vop2 { op: VectorAlu2Op::AddF32, vdst: INST_VGPR, src0: Operand::InlineFloat(0.5f32.to_bits()), vsrc1: INST_VGPR });
                        ins.push(Inst::Vop2 { op: VectorAlu2Op::MulF32, vdst: INST_VGPR, src0: Operand::Literal((1.0f32 / r as f32).to_bits()), vsrc1: INST_VGPR });
                        ins.push(Inst::Vop1 { op: VectorAlu1Op::CvtU32F32, vdst: INST_VGPR, src0: Operand::Vgpr(INST_VGPR) });
                    }
                }
            }
            INST_VGPR
        } else {
            IDX_VGPR
        };
        let vdata = (ATTR_VGPR_BASE + 4 * reg) as u8;
        ins.push(Inst::Mtbuf {
            op: MtbufOp::LoadFormatXyzw,
            vdata,
            vaddr,
            srsrc: desc_of(e.slot),
            soffset: None,
            offset: e.offset as u16,
            format: fmt,
            offen: false,
            idxen: true,
            glc: false,
            slc: false,
            dlc: false,
            tfe: false,
        });
        if swap {
            ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: TMP_VGPR, src0: Operand::Vgpr(vdata) });
            ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: vdata, src0: Operand::Vgpr(vdata + 2) });
            ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: vdata + 2, src0: Operand::Vgpr(TMP_VGPR) });
        }
        if force_w {
            ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: vdata + 3, src0: Operand::InlineFloat(1.0f32.to_bits()) });
        }
    }
    for reg in zero_regs {
        for c in 0..4u8 {
            ins.push(Inst::Vop1 { op: VectorAlu1Op::MovB32, vdst: (ATTR_VGPR_BASE + 4 * reg) as u8 + c, src0: Operand::InlineInt(0) });
        }
    }
    let mut out = Vec::with_capacity(code.len() + ins.len() * 8);
    out.extend_from_slice(&code[..pc]);
    for i in &ins {
        for w in hamlet_rdna::enc::encode_inst(i) {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out.extend_from_slice(&code[pc + 4..]);
    Ok(out)
}

/// The VS code to compile for a pipeline: `vs` itself, or (when it calls a fetch subroutine)
/// `vs` with the call replaced by an inline fetch of `layout`. Logs each patched or refused
/// shader once.
pub fn resolve_vs(vs: Vec<u8>, vs_dxbc: &[u8], layout: Option<&[InputElement]>) -> Vec<u8> {
    if fetch_call_offset(&vs).is_none() {
        return vs;
    }
    let sig = input_signature(vs_dxbc);
    let hash = crate::gpu::fnv1a64(&vs);
    let r = match layout {
        Some(l) => splice_fetch(&vs, l, &sig),
        None => Err("s_swappc_b64 fetch call: no input layout".into()),
    };
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    let first = SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(hash);
    match r {
        Ok(code) => {
            if first {
                eprintln!(
                    "[hamlet-d3d12x] fetch-shader vs={hash:016x} -> {:016x} sig={:?} layout={:?}",
                    crate::gpu::fnv1a64(&code),
                    sig.iter().map(|s| (s.semantic.as_str(), s.index, s.register, s.mask, s.system_value)).collect::<Vec<_>>(),
                    layout.unwrap_or_default().iter().map(|e| (e.semantic.as_str(), e.index, e.format, e.slot, e.offset, e.per_instance, e.step_rate)).collect::<Vec<_>>()
                );
            }
            code
        }
        Err(e) => {
            if first {
                eprintln!("[hamlet-d3d12x] fetch-shader vs={hash:016x} not patched: {e}");
            }
            vs
        }
    }
}

/// Diagnosis `HAMLET_CS_PATCH=<hash>:<pc>=<word>[,<pc>=<word>..][;<hash>:..]` (m6 p3j, all hex):
/// overwrite single 32-bit instruction words of the shader whose code hashes to `<hash>`
/// before it is compiled (same length, so nothing moves), e.g. to store an intermediate
/// register instead of the result. Off unless set.
pub fn diag_patch(mut code: Vec<u8>) -> Vec<u8> {
    let Ok(spec) = std::env::var("HAMLET_CS_PATCH") else { return code };
    let hash = crate::gpu::fnv1a64(&code);
    for group in spec.split(';') {
        let Some((h, words)) = group.split_once(':') else { continue };
        if u64::from_str_radix(h.trim(), 16).ok() != Some(hash) {
            continue;
        }
        for w in words.split(',') {
            let Some((pc, val)) = w.split_once('=') else { continue };
            let (Ok(pc), Ok(val)) = (usize::from_str_radix(pc.trim(), 16), u32::from_str_radix(val.trim(), 16)) else { continue };
            if pc % 4 == 0 && pc + 4 <= code.len() {
                code[pc..pc + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        eprintln!("[hamlet-d3d12x] diag-patch {hash:016x} -> {:016x}: {words}", crate::gpu::fnv1a64(&code));
    }
    code
}
