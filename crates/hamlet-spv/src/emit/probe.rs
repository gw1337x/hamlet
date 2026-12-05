//! `HAMLET_PIXEL_PRINTF`: per-invocation register probe (clean-room, diagnostics only).
//!
//! With `CompileOptions::probe == Some(spec)` the module records the registers of exactly one
//! pixel (`FragCoord.xy == spec`) or dispatch thread (`workgroup * local_size + local id ==
//! spec`) into the diagnostics buffer's probe region (`PROBE_*`, past the 512-byte reports):
//!
//! ```text
//! PROBE_COUNT u32  records attempted (atomic add; may exceed PROBE_MAX_RECORDS)
//! PROBE_X, PROBE_Y u32  the watched coordinate (written by the first record)
//! PROBE_REC   PROBE_MAX_RECORDS x 32 B: tag, a, b, c, d, pc_bytes, aux, work
//! ```
//!
//! Tags: [`PROBE_TAG_ENTRY0`] user SGPRs s0..s3, [`PROBE_TAG_ENTRY1`] s4..s7 (aux = lane id),
//! [`PROBE_TAG_IMAGE`] image-op result VGPRs (aux = first descriptor SGPR),
//! [`PROBE_TAG_EXIT`] v0..v3 at `s_endpgm` (a pixel shader's exported colour). `work` is the
//! shader id push constant (the GPU marker sequence number). Without the probe option none of
//! this code is emitted, so un-probed modules are unchanged.

use super::*;
use hamlet_rdna::MimgInst;

/// Byte offset (inside one frame slot's diagnostics region) of the probe record counter.
pub const PROBE_COUNT: u64 = 512;
pub const PROBE_X: u64 = 516;
pub const PROBE_Y: u64 = 520;
/// First record.
pub const PROBE_REC: u64 = 528;
/// Bytes per record (eight u32).
pub const PROBE_REC_BYTES: u64 = 32;
/// Records kept per frame slot.
pub const PROBE_MAX_RECORDS: u32 = 120;
/// End of the probe region; `hamlet-vk` sizes a slot's diagnostics region to it.
pub const PROBE_END: u64 = PROBE_REC + PROBE_MAX_RECORDS as u64 * PROBE_REC_BYTES;
const _: () = assert!(PROBE_END <= 4608);

pub const PROBE_TAG_ENTRY0: u32 = 1;
pub const PROBE_TAG_ENTRY1: u32 = 4;
pub const PROBE_TAG_IMAGE: u32 = 2;
pub const PROBE_TAG_EXIT: u32 = 3;
/// NaN-birth mode (`HAMLET_PIXEL_PRINTF=<hash>@nan`, `ProbeSpec { x: PROBE_NAN, y: PROBE_NAN }`):
/// every invocation is probed and the only records are float VALU results that are NaN / Inf
/// while all their float sources are finite: `[dst, src0, src1, src2]`, `aux` = `x | y << 16`
/// of the pixel (0 for compute).
pub const PROBE_TAG_NAN: u32 = 5;
pub const PROBE_NAN: u32 = u32::MAX;
/// m6 p3m9, pixel stage: the four source VGPRs of an `exp mrt<n>` (raw; a compressed export
/// packs two f16 per register). `aux` = `n | compr << 8 | en << 16`.
pub const PROBE_TAG_EXPORT: u32 = 6;
/// m6 p3m9: the first four destination SGPRs of an SMEM load (descriptor or buffer data).
/// `aux` = `sbase | first dst << 8 | dwords << 16`.
pub const PROBE_TAG_SMEM: u32 = 7;

/// Lattice mode (m6 p3m9, `HAMLET_PIXEL_PRINTF=<hash>[+<hash>]@grid:PX,PY,OX,OY`, pixel stage):
/// every pixel with `x % PX == OX && y % PY == OY` is probed. `ProbeSpec::x` / `y` hold
/// [`PROBE_LATTICE`]` | period << 12 | offset`; a record's `pc` dword carries the lattice cell
/// (`x / PX << 20 | y / PY << 26`) above the 20 bits of the pc, and up to
/// [`PROBE_LATTICE_MAX_RECORDS`] records are kept (`hamlet-vk` sizes the slot to match).
pub const PROBE_LATTICE: u32 = 0x8000_0000;
pub const PROBE_LATTICE_MAX_RECORDS: u32 = 1_000_000;
/// End of the probe region of a lattice-mode slot.
pub const PROBE_LATTICE_END: u64 = PROBE_REC + PROBE_LATTICE_MAX_RECORDS as u64 * PROBE_REC_BYTES;

/// `ProbeSpec` coordinate of a lattice axis (`period` in 1..4095, `offset < period`).
pub fn probe_lattice_coord(period: u32, offset: u32) -> Option<u32> {
    (period > 0 && period < 0xFFF && offset < period).then_some(PROBE_LATTICE | period << 12 | offset)
}

/// `(period, offset)` of a lattice coordinate (`None`: an exact coordinate or the NaN mode).
pub fn probe_lattice_axis(v: u32) -> Option<(u32, u32)> {
    (v != PROBE_NAN && v & PROBE_LATTICE != 0).then_some(((v >> 12) & 0xFFF, v & 0xFFF)).filter(|&(p, o)| p > 0 && o < p)
}

/// `true` for a lattice-mode spec (both axes).
pub fn probe_is_lattice(x: u32, y: u32) -> bool {
    probe_lattice_axis(x).is_some() && probe_lattice_axis(y).is_some()
}

/// Trace flag of a lattice x coordinate (`@trace:PX,PY,OX,OY`): besides the usual records,
/// every 32-bit float VALU result of a probed pixel is recorded with its sources
/// ([`PROBE_TAG_VALU`]: `[dst, src0, src1, src2]`).
pub const PROBE_TRACE: u32 = 0x4000_0000;
pub const PROBE_TAG_VALU: u32 = 8;

/// `true` for a lattice spec with the trace flag.
pub fn probe_is_trace(x: u32, y: u32) -> bool {
    probe_is_lattice(x, y) && x & PROBE_TRACE != 0
}

const OP_U_DIV: u16 = 134;

/// The destination VGPR and float sources of a 32-bit float VALU instruction (`None` for
/// anything else: integer ops, float -> int conversions, packed / 16-bit ops, compares).
fn probe_float_op(i: &Inst) -> Option<(u8, [Option<Operand>; 3])> {
    fn is_float(name: &str) -> bool {
        name.ends_with("F32") && (!name.starts_with("Cvt") || name.starts_with("CvtF32"))
    }
    match i {
        Inst::Vop1 { op, vdst, src0 } if is_float(&format!("{op:?}")) => Some((*vdst, [Some(*src0), None, None])),
        Inst::Vop3Vop1 { op, vdst, src0, .. } if is_float(&format!("{op:?}")) => Some((*vdst, [Some(*src0), None, None])),
        Inst::Vop2 { op, vdst, src0, vsrc1 } if is_float(&format!("{op:?}")) => {
            let acc = format!("{op:?}").starts_with("Fmac").then_some(Operand::Vgpr(*vdst));
            Some((*vdst, [Some(*src0), Some(Operand::Vgpr(*vsrc1)), acc]))
        }
        Inst::Vop3Vop2 { op, vdst, src0, src1, .. } if is_float(&format!("{op:?}")) => {
            let acc = format!("{op:?}").starts_with("Fmac").then_some(Operand::Vgpr(*vdst));
            Some((*vdst, [Some(*src0), Some(*src1), acc]))
        }
        Inst::Vop3 { op, vdst, src0, src1, src2, .. } if is_float(&format!("{op:?}")) => Some((*vdst, [Some(*src0), Some(*src1), Some(*src2)])),
        Inst::Vop2K { op, vdst, src0, vsrc1, .. } if !op.is_f16() => Some((*vdst, [Some(*src0), Some(Operand::Vgpr(*vsrc1)), None])),
        Inst::Vop3Omod { inst, .. } => probe_float_op(inst),
        _ => None,
    }
}

impl SpvBuilder {
    /// At function entry (after the ABI is seeded): compute "this invocation is the watched
    /// one" once and record the entry SGPRs. Only pixel and compute stages are probed.
    pub(super) fn probe_begin(&mut self, wg_vec: u32, lid_vec: u32) {
        let Some(spec) = self.opts.probe else { return };
        let ty_bool = self.ty_bool;
        if spec.x == PROBE_NAN && spec.y == PROBE_NAN {
            if matches!(self.stage, ShaderStage::Pixel | ShaderStage::Compute) {
                self.probe_m = Some(self.const_true);
            }
            return;
        }
        let m = match self.stage {
            ShaderStage::Pixel => {
                let var = self.frag_coord_var();
                let ty_v4 = self.vec_type(self.ty_f32, 4);
                let fc = self.op1(OP_LOAD, ty_v4, var);
                let mut eq = None;
                let lattice = probe_is_lattice(spec.x, spec.y);
                let mut cell = self.const_u32(0);
                for (k, want) in [(0u32, spec.x), (1u32, spec.y)] {
                    let f = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, fc, k]));
                    let u = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, f);
                    let e = if lattice {
                        let (period, offset) = probe_lattice_axis(want).expect("lattice axis");
                        let cp = self.const_u32(period);
                        let co = self.const_u32(offset);
                        let m = self.op2(OP_U_MOD, self.ty_u32, u, cp);
                        let q = self.op2(OP_U_DIV, self.ty_u32, u, cp);
                        let c63 = self.const_u32(63);
                        let q = self.op2(OP_BITWISE_AND, self.ty_u32, q, c63);
                        let sh = self.const_u32(20 + 6 * k);
                        let q = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, q, sh);
                        cell = self.op2(OP_BITWISE_OR, self.ty_u32, cell, q);
                        self.op2(OP_I_EQUAL, ty_bool, m, co)
                    } else {
                        let c = self.const_u32(want);
                        self.op2(OP_I_EQUAL, ty_bool, u, c)
                    };
                    eq = Some(match eq {
                        None => e,
                        Some(prev) => self.op2(OP_LOGICAL_AND, ty_bool, prev, e),
                    });
                }
                if lattice {
                    self.probe_cell = Some(cell);
                }
                eq.unwrap()
            }
            ShaderStage::Compute => {
                let [lx, ly, _] = self.opts.local_size;
                let mut eq = None;
                for (k, want, local) in [(0u32, spec.x, lx), (1u32, spec.y, ly)] {
                    let wg = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, wg, wg_vec, k]));
                    let li = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, li, lid_vec, k]));
                    let cl = self.const_u32(local);
                    let base = self.op2(OP_I_MUL, self.ty_u32, wg, cl);
                    let g = self.op2(OP_I_ADD, self.ty_u32, base, li);
                    let c = self.const_u32(want);
                    let e = self.op2(OP_I_EQUAL, ty_bool, g, c);
                    eq = Some(match eq {
                        None => e,
                        Some(prev) => self.op2(OP_LOGICAL_AND, ty_bool, prev, e),
                    });
                }
                eq.unwrap()
            }
            _ => return,
        };
        self.probe_m = Some(m);
        let lane = self.val_lane_id;
        for (tag, first) in [(PROBE_TAG_ENTRY0, 0u8), (PROBE_TAG_ENTRY1, 4u8)] {
            let vals = self.probe_sgprs(first);
            self.probe_record(tag, vals, 0, lane);
        }
    }

    fn probe_trace_mode(&self) -> bool {
        self.probe_m.is_some() && self.opts.probe.is_some_and(|p| probe_is_trace(p.x, p.y))
    }

    /// The float sources of `inst_ref` (a 32-bit float VALU op whose source registers exist),
    /// read before it is lowered, for the NaN-birth and trace records.
    fn probe_capture_srcs(&mut self, inst_ref: &Inst) {
        self.probe_src = None;
        if let Some((_, srcs)) = probe_float_op(inst_ref) {
            let mut ids = [0u32; 3];
            for (k, o) in srcs.into_iter().enumerate() {
                ids[k] = match o {
                    Some(Operand::Vgpr(v)) if !self.vgpr_vars.contains_key(&v) => return,
                    Some(Operand::Sgpr(r)) if r < 106 && !self.sgpr_vars.contains_key(&r) => return,
                    Some(op) => self.read_operand_u32(op),
                    None => self.const_u32(0),
                };
            }
            self.probe_src = Some(ids);
        }
    }

    fn probe_nan_mode(&self) -> bool {
        self.probe_m.is_some() && self.opts.probe.is_some_and(|p| p.x == PROBE_NAN && p.y == PROBE_NAN)
    }

    fn probe_sgprs(&mut self, first: u8) -> [u32; 4] {
        let mut out = [0; 4];
        for (k, o) in out.iter_mut().enumerate() {
            let s = first + k as u8;
            *o = if self.sgpr_vars.contains_key(&s) { self.read_sgpr(s) } else { self.const_u32(0) };
        }
        out
    }

    fn probe_vgprs(&mut self, first: u8, n: usize) -> [u32; 4] {
        let mut out = [0; 4];
        for (k, o) in out.iter_mut().enumerate() {
            let v = first + k as u8;
            *o = if k < n && self.vgpr_vars.contains_key(&v) { self.read_vgpr(v) } else { self.const_u32(0) };
        }
        out
    }

    /// Before lowering `inst`: the exit record at `s_endpgm`.
    pub(super) fn probe_before(&mut self, pc_bytes: u32, inst_ref: &Inst) {
        if self.probe_nan_mode() {
            self.probe_capture_srcs(inst_ref);
            return;
        }
        if self.probe_trace_mode() {
            self.probe_capture_srcs(inst_ref);
        }
        if self.probe_m.is_some()
            && self.stage == ShaderStage::Pixel
            && let Inst::Exp { target: hamlet_rdna::ExpTarget::Mrt(t), en, vsrc, compr, .. } = inst_ref
        {
            let mut vals = [0u32; 4];
            for (k, o) in vals.iter_mut().enumerate() {
                *o = if self.vgpr_vars.contains_key(&vsrc[k]) { self.read_vgpr(vsrc[k]) } else { self.const_u32(0) };
            }
            let aux = self.const_u32(*t as u32 | (*compr as u32) << 8 | (*en as u32) << 16);
            let active = self.emit_lane_active();
            self.probe_record_if(active, PROBE_TAG_EXPORT, vals, pc_bytes, aux);
        }
        if self.probe_m.is_some() && matches!(inst_ref, Inst::EndPgm) {
            let vals = self.probe_vgprs(0, 4);
            let aux = self.const_u32(0);
            self.probe_record(PROBE_TAG_EXIT, vals, pc_bytes, aux);
        }
    }

    /// After lowering `inst`: the result of an image load / sample / gather (lane-active only).
    pub(super) fn probe_after(&mut self, pc_bytes: u32, inst_ref: &Inst) {
        if self.probe_m.is_none() {
            return;
        }
        if self.probe_nan_mode() {
            let (Some(srcs), Some((vdst, _))) = (self.probe_src.take(), probe_float_op(inst_ref)) else { return };
            if !self.vgpr_vars.contains_key(&vdst) {
                return;
            }
            let dst = self.read_vgpr(vdst);
            let ty_bool = self.ty_bool;
            let c_exp = self.const_u32(0x7f80_0000);
            let finite = |b: &mut Self, v: u32| {
                let e = b.op2(OP_BITWISE_AND, b.ty_u32, v, c_exp);
                b.op2(OP_I_NOT_EQUAL, ty_bool, e, c_exp)
            };
            let dst_ok = finite(self, dst);
            let mut cond = self.op1(OP_LOGICAL_NOT, ty_bool, dst_ok);
            for s in srcs {
                let ok = finite(self, s);
                cond = self.op2(OP_LOGICAL_AND, ty_bool, cond, ok);
            }
            let active = self.emit_lane_active();
            cond = self.op2(OP_LOGICAL_AND, ty_bool, cond, active);
            let aux = if self.stage == ShaderStage::Pixel {
                let var = self.frag_coord_var();
                let ty_v4 = self.vec_type(self.ty_f32, 4);
                let fc = self.op1(OP_LOAD, ty_v4, var);
                let mut xy = [0u32; 2];
                for (k, o) in xy.iter_mut().enumerate() {
                    let f = self.id();
                    self.body.push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_f32, f, fc, k as u32]));
                    *o = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, f);
                }
                let c16 = self.const_u32(16);
                let hi = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, xy[1], c16);
                self.op2(OP_BITWISE_OR, self.ty_u32, xy[0], hi)
            } else {
                self.const_u32(0)
            };
            self.probe_record_if(cond, PROBE_TAG_NAN, [dst, srcs[0], srcs[1], srcs[2]], pc_bytes, aux);
            return;
        }
        if self.probe_trace_mode()
            && let (Some(srcs), Some((vdst, _))) = (self.probe_src.take(), probe_float_op(inst_ref))
            && self.vgpr_vars.contains_key(&vdst)
        {
            let dst = self.read_vgpr(vdst);
            let active = self.emit_lane_active();
            let aux = self.const_u32(vdst as u32);
            self.probe_record_if(active, PROBE_TAG_VALU, [dst, srcs[0], srcs[1], srcs[2]], pc_bytes, aux);
            return;
        }
        if let Inst::Smem { op, sdst: hamlet_rdna::ScalarDst::Sgpr(first), sbase, .. } = inst_ref {
            let n = op.dwords().min(4);
            let mut vals = [0u32; 4];
            for (k, o) in vals.iter_mut().enumerate() {
                let r = first + k as u8;
                *o = if (k as u8) < n && self.sgpr_vars.contains_key(&r) { self.read_sgpr(r) } else { self.const_u32(0) };
            }
            let aux = self.const_u32(*sbase as u32 | (*first as u32) << 8 | (op.dwords() as u32) << 16);
            self.probe_record(PROBE_TAG_SMEM, vals, pc_bytes, aux);
            return;
        }
        let Inst::Mimg(m) = inst_ref else { return };
        if !probe_image_result(m) {
            return;
        }
        let n = (m.dmask.count_ones() as usize).clamp(1, 4);
        let active = self.emit_lane_active();
        let vals = self.probe_vgprs(m.vdata, n);
        let aux = self.const_u32(m.srsrc as u32);
        self.probe_record_if(active, PROBE_TAG_IMAGE, vals, pc_bytes, aux);
    }

    fn probe_record(&mut self, tag: u32, vals: [u32; 4], pc_bytes: u32, aux: u32) {
        let t = self.const_true;
        self.probe_record_if(t, tag, vals, pc_bytes, aux);
    }

    /// `if match && cond && diag bound { claim a record slot; store it }`.
    fn probe_record_if(&mut self, cond: u32, tag: u32, vals: [u32; 4], pc_bytes: u32, aux: u32) {
        let Some(m) = self.probe_m else { return };
        let tag = self.const_u32(tag);
        let pc = self.const_u32(pc_bytes);
        let pc = match self.probe_cell {
            Some(cell) => self.op2(OP_BITWISE_OR, self.ty_u32, pc, cell),
            None => pc,
        };
        let c0_64 = self.const_u64(0);
        let has_diag = self.op2(OP_I_NOT_EQUAL, self.ty_bool, self.val_diag_bda, c0_64);
        let t0 = self.op2(OP_LOGICAL_AND, self.ty_bool, m, has_diag);
        let trig = self.op2(OP_LOGICAL_AND, self.ty_bool, t0, cond);
        let (lbl_hit, lbl_merge) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[trig, lbl_hit, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_hit]));
        let c_cnt = self.const_u64(PROBE_COUNT);
        let cnt_addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, c_cnt);
        let p_cnt = self.psb_u32_ptr(cnt_addr);
        let c_dev = self.const_u32(SCOPE_DEVICE);
        let c_sem = self.const_u32(SEM_NONE);
        let c1 = self.const_u32(1);
        let prev = self.id();
        self.body.push(inst(OP_ATOMIC_I_ADD, &[self.ty_u32, prev, p_cnt, c_dev, c_sem, c1]));
        let c_max = self.const_u32(if self.probe_cell.is_some() { PROBE_LATTICE_MAX_RECORDS } else { PROBE_MAX_RECORDS });
        let fits = self.op2(OP_U_LESS_THAN, self.ty_bool, prev, c_max);
        let (lbl_store, lbl_done) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_done, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_store, lbl_done]));
        self.body.push(inst(OP_LABEL, &[lbl_store]));
        let prev64 = self.op1(OP_U_CONVERT, self.ty_u64, prev);
        let c_stride = self.const_u64(PROBE_REC_BYTES);
        let off = self.op2(OP_I_MUL, self.ty_u64, prev64, c_stride);
        let c_rec = self.const_u64(PROBE_REC);
        let rec_off = self.op2(OP_I_ADD, self.ty_u64, off, c_rec);
        let rec = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, rec_off);
        let words = [tag, vals[0], vals[1], vals[2], vals[3], pc, aux, self.val_shader_id];
        for (k, w) in words.into_iter().enumerate() {
            let ck = self.const_u64(4 * k as u64);
            let addr = self.op2(OP_I_ADD, self.ty_u64, rec, ck);
            self.store_psb_u32(addr, w);
        }
        // The first record also names the watched coordinate (for the CPU-side print).
        let c0 = self.const_u32(0);
        let first = self.op2(OP_I_EQUAL, self.ty_bool, prev, c0);
        let (lbl_xy, lbl_xy_done) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_xy_done, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[first, lbl_xy, lbl_xy_done]));
        self.body.push(inst(OP_LABEL, &[lbl_xy]));
        let spec = self.opts.probe.expect("probe spec");
        for (off, v) in [(PROBE_X, spec.x), (PROBE_Y, spec.y)] {
            let co = self.const_u64(off);
            let addr = self.op2(OP_I_ADD, self.ty_u64, self.val_diag_bda, co);
            let cv = self.const_u32(v);
            self.store_psb_u32(addr, cv);
        }
        self.body.push(inst(OP_BRANCH, &[lbl_xy_done]));
        self.body.push(inst(OP_LABEL, &[lbl_xy_done]));
        self.body.push(inst(OP_BRANCH, &[lbl_done]));
        self.body.push(inst(OP_LABEL, &[lbl_done]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }
}

/// Image ops whose VGPR result is worth recording (loads, samples, gathers).
fn probe_image_result(m: &MimgInst) -> bool {
    use hamlet_rdna::MimgOp::*;
    !m.op.is_atomic()
        && !m.op.is_bvh()
        && !matches!(m.op, Store | StoreMip | StorePck | StoreMipPck | GetResinfo)
}
