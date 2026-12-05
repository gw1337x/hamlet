//! Typed buffer views (`Buffer<T>` / `RWBuffer<T>`): `buffer_{load,store}_format_*` take the
//! element format from the buffer descriptor at run time (m6 p3g).
//!
//! The frontend writes a view's descriptor as `base | stride << 48`, `num_records`, and in the
//! low byte of dword 3 Hamlet's **typed-buffer format word** ([`typed_buffer_word`]):
//!
//! | bits | field |
//! |---|---|
//! | `[1:0]` | component width class: 0 = 8 bit, 1 = 16 bit, 2 = 32 bit, 3 = packed |
//! | `[3:2]` | components - 1 |
//! | `[6:4]` | numeric type ([`TYPED_UINT`] .. [`TYPED_FLOAT`]) |
//! | `[7]` | valid ([`TYPED_VALID`]): the view is typed |
//!
//! Packed elements are one dword: `10:10:10:2` (4 components, `UNORM` / `UINT`) or the
//! `11:11:10` small-float triple (3 components, `FLOAT`).
//!
//! A descriptor without the valid bit (raw and structured views, descriptors a shader builds
//! itself) keeps the earlier lowering: raw dwords, or raw halves for the `d16` forms. Before
//! this module every format op used that lowering and typed views had stride 0, so an indexed
//! load read element 0 as a dword whatever the index or the format was; the loop counts the
//! title's culling passes read that way ran into the iteration guard and into the GPU timeout.
//!
//! Elements narrower than a dword are read from (and written into) their containing dword;
//! narrow stores are atomic on that dword, so lanes writing neighbouring elements never race.

use super::*;
use hamlet_rdna::MubufOp;

/// Width classes of the format word.
pub const TYPED_W8: u32 = 0;
pub const TYPED_W16: u32 = 1;
pub const TYPED_W32: u32 = 2;
pub const TYPED_PACKED: u32 = 3;
/// Numeric types of the format word.
pub const TYPED_UINT: u32 = 0;
pub const TYPED_SINT: u32 = 1;
pub const TYPED_UNORM: u32 = 2;
pub const TYPED_SNORM: u32 = 3;
pub const TYPED_FLOAT: u32 = 4;
/// Set in every typed view's format word.
pub const TYPED_VALID: u32 = 0x80;

/// Format word of a typed view: `class` = `TYPED_W*` / [`TYPED_PACKED`], `components` 1..=4,
/// `numeric` = `TYPED_UINT` ..= `TYPED_FLOAT`.
pub const fn typed_buffer_word(class: u32, components: u32, numeric: u32) -> u32 {
    TYPED_VALID | (class & 3) | (((components - 1) & 3) << 2) | ((numeric & 7) << 4)
}

/// Element size in bytes of a format word (`None` when the valid bit is clear).
pub const fn typed_buffer_bytes(word: u32) -> Option<u32> {
    if word & TYPED_VALID == 0 {
        return None;
    }
    let class = word & 3;
    let comps = ((word >> 2) & 3) + 1;
    Some(if class == TYPED_PACKED { 4 } else { comps << class })
}

/// Run-time fields of the descriptor's format word.
struct TypedFmt {
    typed: u32,
    class: u32,
    is8: u32,
    is16: u32,
    is32: u32,
    ncomp: u32,
    num: u32,
    /// Numeric type is `UNORM`, `SNORM` or `FLOAT` (registers hold float bits).
    is_flt: u32,
}

impl SpvBuilder {
    fn typed_fmt_from_d3(&mut self, d3: u32) -> TypedFmt {
        let v = self.u32_and_const(d3, TYPED_VALID);
        let typed = self.u32_nonzero(v);
        let class = self.u32_and_const(d3, 3);
        let eq = |s: &mut Self, a: u32, k: u32| {
            let c = s.const_u32(k);
            s.op2(OP_I_EQUAL, s.ty_bool, a, c)
        };
        let is8 = eq(self, class, TYPED_W8);
        let is16 = eq(self, class, TYPED_W16);
        let is32 = eq(self, class, TYPED_W32);
        let c2 = self.const_u32(2);
        let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d3, c2);
        let nm1 = self.u32_and_const(sh, 3);
        let c1 = self.const_u32(1);
        let ncomp = self.op2(OP_I_ADD, self.ty_u32, nm1, c1);
        let c4 = self.const_u32(4);
        let sh = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, d3, c4);
        let num = self.u32_and_const(sh, 7);
        let c_unorm = self.const_u32(TYPED_UNORM);
        let is_flt = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, num, c_unorm);
        TypedFmt { typed, class, is8, is16, is32, ncomp, num, is_flt }
    }

    fn typed_fmt(&mut self, srsrc: u8) -> (u32, TypedFmt) {
        let d3_raw = self.read_sgpr(srsrc.wrapping_add(3));
        let d3 = self.subgroup_broadcast_first_u32(d3_raw);
        let fmt = self.typed_fmt_from_d3(d3);
        (d3, fmt)
    }

    fn sel_u32(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        self.select(self.ty_u32, cond, a, b)
    }

    fn shr_const(&mut self, v: u32, by: u32) -> u32 {
        if by == 0 {
            return v;
        }
        let c = self.const_u32(by);
        self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, v, c)
    }

    fn shl_const(&mut self, v: u32, by: u32) -> u32 {
        if by == 0 {
            return v;
        }
        let c = self.const_u32(by);
        self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, v, c)
    }

    /// `num == k` of the format word.
    fn typed_num_is(&mut self, f: &TypedFmt, k: u32) -> u32 {
        let c = self.const_u32(k);
        self.op2(OP_I_EQUAL, self.ty_bool, f.num, c)
    }

    /// Select by width class: 32 bit, 16 bit, 8 bit, packed.
    fn typed_by_class(&mut self, f: &TypedFmt, v32: u32, v16: u32, v8: u32, vp: u32) -> u32 {
        let a = self.sel_u32(f.is8, v8, vp);
        let b = self.sel_u32(f.is16, v16, a);
        self.sel_u32(f.is32, v32, b)
    }

    /// Bit width of component `c`'s field as a constant per class (packed: by numeric type).
    fn typed_width(&mut self, f: &TypedFmt, c: u32) -> u32 {
        let (w32, w16, w8) = (self.const_u32(32), self.const_u32(16), self.const_u32(8));
        // 10:10:10:2 or 11:11:10.
        let w10 = self.const_u32(if c == 3 { 2 } else { 10 });
        let w11 = self.const_u32(if c == 2 { 10 } else { 11 });
        let is_float = self.typed_num_is(f, TYPED_FLOAT);
        let wp = self.sel_u32(is_float, w11, w10);
        self.typed_by_class(f, w32, w16, w8, wp)
    }

    /// Register value of component `c` of a typed element whose dwords are `d` (`d[0]`
    /// already shifted to the element's first byte).
    fn typed_decode(&mut self, f: &TypedFmt, d: &[u32], c: u32) -> u32 {
        let is_float = self.typed_num_is(f, TYPED_FLOAT);
        let raw32 = d[(c as usize).min(d.len() - 1)];
        let h = d[((c / 2) as usize).min(d.len() - 1)];
        let h = self.shr_const(h, 16 * (c % 2));
        let raw16 = self.u32_and_const(h, 0xFFFF);
        let b = self.shr_const(d[0], 8 * c);
        let raw8 = self.u32_and_const(b, 0xFF);
        let p = self.shr_const(d[0], 10 * c);
        let p10 = self.u32_and_const(p, if c == 3 { 3 } else { 0x3FF });
        let p11 = match c {
            0 => self.u32_and_const(d[0], 0x7FF),
            1 => {
                let s = self.shr_const(d[0], 11);
                self.u32_and_const(s, 0x7FF)
            }
            2 => self.shr_const(d[0], 22),
            _ => self.const_u32(0),
        };
        let rawp = self.sel_u32(is_float, p11, p10);
        let raw = self.typed_by_class(f, raw32, raw16, raw8, rawp);

        // Sign extension from the field width.
        let width = self.typed_width(f, c);
        let c32 = self.const_u32(32);
        let up = self.op2(OP_I_SUB, self.ty_u32, c32, width);
        let shl = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, up);
        let sext = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, shl, up);

        // Normalized: raw * (1 / (2^w - 1)), signed raw * (1 / (2^(w-1) - 1)) clamped at -1.
        // All 6 reciprocals satisfy `max * (1.0f32 / max) == 1.0f32` exact in IEEE binary32,
        // avoiding two ~20-instruction IEEE Newton-Raphson divisions per component.
        let (im16, im8) = (self.const_f32(1.0 / 65535.0), self.const_f32(1.0 / 255.0));
        let imp = self.const_f32(if c == 3 { 1.0 / 3.0 } else { 1.0 / 1023.0 });
        let a = self.select(self.ty_f32, f.is8, im8, imp);
        let inv_maxu = self.select(self.ty_f32, f.is16, im16, a);
        let fu = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, raw);
        let un = self.op2(OP_F_MUL, self.ty_f32, fu, inv_maxu);
        let unorm = self.bitcast_u32(un);
        let (is16, is8) = (self.const_f32(1.0 / 32767.0), self.const_f32(1.0 / 127.0));
        let inv_maxs = self.select(self.ty_f32, f.is16, is16, is8);
        let fs = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, sext);
        let sn = self.op2(OP_F_MUL, self.ty_f32, fs, inv_maxs);
        let neg1 = self.const_f32(-1.0);
        let sn = self.glsl(self.ty_f32, GLSL_NMAX, &[sn, neg1]);
        let snorm = self.bitcast_u32(sn);

        // Float: f32 bits, a half, or an unsigned small float left-aligned into a half.
        let f16 = self.f16_to_f32(raw16);
        let f16 = self.bitcast_u32(f16);
        let small = self.shl_const(p11, if c == 2 { 5 } else { 4 });
        let fp = self.f16_to_f32(small);
        let fp = self.bitcast_u32(fp);
        let a = self.sel_u32(f.is16, f16, fp);
        let flt = self.sel_u32(f.is32, raw32, a);

        let is_sint = self.typed_num_is(f, TYPED_SINT);
        let is_unorm = self.typed_num_is(f, TYPED_UNORM);
        let is_snorm = self.typed_num_is(f, TYPED_SNORM);
        let v = self.sel_u32(is_sint, sext, raw);
        let v = self.sel_u32(is_unorm, unorm, v);
        let v = self.sel_u32(is_snorm, snorm, v);
        let v = self.sel_u32(is_float, flt, v);

        // Components the element does not have read (0, 0, 0, 1).
        let cc = self.const_u32(c);
        let present = self.op2(OP_U_LESS_THAN, self.ty_bool, cc, f.ncomp);
        let dflt = if c == 3 {
            let one_i = self.const_u32(1);
            let one_f = self.const_u32(1.0f32.to_bits());
            self.sel_u32(f.is_flt, one_f, one_i)
        } else {
            self.const_u32(0)
        };
        self.sel_u32(present, v, dflt)
    }

    /// Field bits of component `c` of a typed element for register value `v`.
    fn typed_encode(&mut self, f: &TypedFmt, v: u32, c: u32) -> u32 {
        let is_float = self.typed_num_is(f, TYPED_FLOAT);
        // Field mask `2^w - 1`: pure 32-bit under `fast_codegen` (avoids 64-bit shift).
        let mask = if self.fast_codegen {
            let m32 = self.const_u32(u32::MAX);
            let m16 = self.const_u32(0xFFFF);
            let m8 = self.const_u32(0xFF);
            let m10 = self.const_u32(if c == 3 { 3 } else { 0x3FF });
            let m11 = self.const_u32(if c == 2 { 0x3FF } else { 0x7FF });
            let mp = self.sel_u32(is_float, m11, m10);
            self.typed_by_class(f, m32, m16, m8, mp)
        } else {
            let width = self.typed_width(f, c);
            let one64 = self.const_u64(1);
            let w64 = self.zext64(width);
            let m64 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, one64, w64);
            let m64 = self.op2(OP_I_SUB, self.ty_u64, m64, one64);
            self.u64_lo(m64)
        };
        let int = self.op2(OP_BITWISE_AND, self.ty_u32, v, mask);

        let fv = self.bitcast_f32(v);
        let (f0, f1, fm1, half) = (self.const_f32(0.0), self.const_f32(1.0), self.const_f32(-1.0), self.const_f32(0.5));
        // UNORM: round(clamp(x, 0, 1) * max); NaN stores 0.
        let (m16, m8) = (self.const_f32(65535.0), self.const_f32(255.0));
        let mp = self.const_f32(if c == 3 { 3.0 } else { 1023.0 });
        let a = self.select(self.ty_f32, f.is8, m8, mp);
        let maxu = self.select(self.ty_f32, f.is16, m16, a);
        let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[fv, f0, f1]);
        let sc = self.op2(OP_F_MUL, self.ty_f32, cl, maxu);
        let sc = self.op2(OP_F_ADD, self.ty_f32, sc, half);
        let unorm = self.op1(OP_CONVERT_F_TO_U, self.ty_u32, sc);
        // SNORM: round(clamp(x, -1, 1) * max) as a two's complement field.
        let (s16, s8) = (self.const_f32(32767.0), self.const_f32(127.0));
        let maxs = self.select(self.ty_f32, f.is16, s16, s8);
        let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[fv, fm1, f1]);
        let sc = self.op2(OP_F_MUL, self.ty_f32, cl, maxs);
        let sc = self.glsl(self.ty_f32, GLSL_ROUND_EVEN, &[sc]);
        let si = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, sc);
        let snorm = self.op2(OP_BITWISE_AND, self.ty_u32, si, mask);
        // FLOAT: f32 bits, a half, or the top bits of a non-negative half (small floats).
        let h = self.f32_to_f16(fv);
        let pos = self.glsl(self.ty_f32, GLSL_NMAX, &[fv, f0]);
        let hp = self.f32_to_f16(pos);
        let small = self.shr_const(hp, if c == 2 { 5 } else { 4 });
        let a = self.sel_u32(f.is16, h, small);
        let flt = self.sel_u32(f.is32, v, a);

        let is_unorm = self.typed_num_is(f, TYPED_UNORM);
        let is_snorm = self.typed_num_is(f, TYPED_SNORM);
        let r = self.sel_u32(is_unorm, unorm, int);
        let r = self.sel_u32(is_snorm, snorm, r);
        self.sel_u32(is_float, flt, r)
    }

    /// `(dword-aligned guest address, bit shift of the first byte)` of `addr`.
    fn typed_align(&mut self, addr: u32) -> (u32, u32) {
        let m = self.const_u64(!3u64);
        let aligned = self.op2(OP_BITWISE_AND, self.ty_u64, addr, m);
        let lo = self.u64_lo(addr);
        let b = self.u32_and_const(lo, 3);
        let sh = self.shl_const(b, 3);
        (aligned, sh)
    }

    /// Shared per-module helper for the general typed-buffer load decoder:
    /// `fn(pt_bda: u64, addr: u64, d3: u32) -> [u32; out_regs]`.
    fn get_or_create_typed_load_slow_fn(&mut self, n: u32, d16: bool) -> (u32, u32) {
        if let Some(&entry) = self.typed_load_fns.get(&(n, d16)) {
            return entry;
        }
        let out_regs = if d16 { n.div_ceil(2) } else { n };
        let c_out = self.const_u32(out_regs);
        let ty_arr = self.id();
        self.types_consts
            .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c_out]));
        let ty_fn = self.get_or_create_fn_type(ty_arr, &[self.ty_u64, self.ty_u64, self.ty_u32]);
        let fn_id = self.id();
        let p_pt = self.id();
        let p_addr = self.id();
        let p_d3 = self.id();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        self.val_page_table_bda = p_pt;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let f = self.typed_fmt_from_d3(p_d3);
        let c0 = self.const_u32(0);
        let (aligned, sh) = self.typed_align(p_addr);
        let raw = self.load_guest_dwords_chunk_safe(aligned, n + 1);
        let c32 = self.const_u32(32);
        let is_aligned = self.op2(OP_I_EQUAL, self.ty_bool, sh, c0);
        let up = self.op2(OP_I_SUB, self.ty_u32, c32, sh);
        let mut d = Vec::with_capacity(n as usize);
        for k in 0..n as usize {
            let lo = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw[k], sh);
            let hi = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw[k + 1], up);
            let joined = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
            d.push(self.sel_u32(is_aligned, raw[k], joined));
        }
        let mut vals = Vec::with_capacity(n as usize);
        for c in 0..n {
            let t = self.typed_decode(&f, &d, c);
            let v = if d16 {
                let fv = self.bitcast_f32(t);
                let th = self.f32_to_f16(fv);
                let ti = self.u32_and_const(t, 0xFFFF);
                let tv = self.sel_u32(f.is_flt, th, ti);
                let h = self.shr_const(d[(c / 2) as usize], 16 * (c % 2));
                let raw_h = self.u32_and_const(h, 0xFFFF);
                self.sel_u32(f.typed, tv, raw_h)
            } else {
                self.sel_u32(f.typed, t, d[c as usize])
            };
            vals.push(v);
        }
        let elems: Vec<u32> = if d16 {
            (0..out_regs)
                .map(|r| {
                    let lo = vals[(2 * r) as usize];
                    match vals.get((2 * r + 1) as usize) {
                        Some(&hi) => {
                            let up = self.shl_const(hi, 16);
                            self.op2(OP_BITWISE_OR, self.ty_u32, lo, up)
                        }
                        None => lo,
                    }
                })
                .collect()
        } else {
            vals
        };
        let arr = self.id();
        let mut ops = vec![ty_arr, arr];
        ops.extend_from_slice(&elems);
        self.body.push(inst(OP_COMPOSITE_CONSTRUCT, &ops));
        self.body.push(inst(OP_RETURN_VALUE, &[arr]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 7);
        fn_insts.push(inst(OP_FUNCTION, &[ty_arr, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_addr]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_d3]));
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.resume_ssa_for_helper(saved_ssa);

        self.typed_load_fns.insert((n, d16), (fn_id, ty_arr));
        (fn_id, ty_arr)
    }

    /// Shared per-module helper for `typed_encode_packed`:
    /// `fn(d3: u32, data[0..in_regs]: u32) -> [u32; 5]` returning `[bytes, e0, e1, e2, e3]`.
    fn get_or_create_typed_encode_fn(&mut self, n: u32, d16: bool) -> (u32, u32) {
        if let Some(&entry) = self.typed_encode_fns.get(&(n, d16)) {
            return entry;
        }
        let in_regs = if d16 { n.div_ceil(2) } else { n };
        let c5 = self.const_u32(5);
        let ty_arr = self.id();
        self.types_consts
            .push(inst(OP_TYPE_ARRAY, &[ty_arr, self.ty_u32, c5]));
        let mut params = vec![self.ty_u32];
        for _ in 0..in_regs {
            params.push(self.ty_u32);
        }
        let ty_fn = self.get_or_create_fn_type(ty_arr, &params);
        let fn_id = self.id();
        let p_d3 = self.id();
        let p_data: Vec<u32> = (0..in_regs).map(|_| self.id()).collect();
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        let f = self.typed_fmt_from_d3(p_d3);
        let c0 = self.const_u32(0);
        let (bytes, e) = self.typed_encode_packed(&f, n, d16, &p_data, c0);
        let arr = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[ty_arr, arr, bytes, e[0], e[1], e[2], e[3]],
        ));
        self.body.push(inst(OP_RETURN_VALUE, &[arr]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 6 + in_regs as usize);
        fn_insts.push(inst(OP_FUNCTION, &[ty_arr, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_d3]));
        for &pd in &p_data {
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, pd]));
        }
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.resume_ssa_for_helper(saved_ssa);

        self.typed_encode_fns.insert((n, d16), (fn_id, ty_arr));
        (fn_id, ty_arr)
    }

    fn call_typed_encode_fn(&mut self, n: u32, d16: bool, d3: u32, data: &[u32]) -> (u32, Vec<u32>) {
        let in_regs = if d16 { n.div_ceil(2) } else { n } as usize;
        let (fn_id, ty_arr) = self.get_or_create_typed_encode_fn(n, d16);
        let c0 = self.const_u32(0);
        let res = self.id();
        let mut ops = vec![ty_arr, res, fn_id, d3];
        for k in 0..in_regs {
            ops.push(if k < data.len() { data[k] } else { c0 });
        }
        self.body.push(inst(OP_FUNCTION_CALL, &ops));
        let bytes = self.id();
        self.body
            .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, bytes, res, 0]));
        let mut e = Vec::with_capacity(4);
        for k in 0..4u32 {
            let ek = self.id();
            self.body
                .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, ek, res, k + 1]));
            e.push(ek);
        }
        (bytes, e)
    }

    /// Compact `OpLoopMerge` byte-wise store loop for the cold non-contiguous page-straddle path:
    /// emits ONE `translate_guest_va_store` + `store_psb_u8` inside a `0..bytes` loop instead of
    /// 7 unrolled page-table translations (~65 ops vs ~310 ops), preserving exact byte semantics
    /// even when an unaligned store straddles a non-contiguous 64 KiB page boundary.
    fn emit_typed_store_straddle_loop(&mut self, addr: u32, bytes: u32, e: [u32; 4]) {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let pred_entry = self.current_block_label();
        let (lbl_head, lbl_body, lbl_cont, lbl_exit) =
            (self.id(), self.id(), self.id(), self.id());
        let i_phi = self.id();
        let i_next = self.id();

        self.body.push(inst(OP_BRANCH, &[lbl_head]));
        self.body.push(inst(OP_LABEL, &[lbl_head]));
        self.body.push(inst(
            OP_PHI,
            &[self.ty_u32, i_phi, c0, pred_entry, i_next, lbl_cont],
        ));
        let cond = self.op2(OP_U_LESS_THAN, self.ty_bool, i_phi, bytes);
        self.body.push(inst(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[cond, lbl_body, lbl_exit]));

        self.body.push(inst(OP_LABEL, &[lbl_body]));
        let dw_idx = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, i_phi, c2);
        let is0 = self.op2(OP_I_EQUAL, self.ty_bool, dw_idx, c0);
        let is1 = self.op2(OP_I_EQUAL, self.ty_bool, dw_idx, c1);
        let is2 = self.op2(OP_I_EQUAL, self.ty_bool, dw_idx, c2);
        let d23 = self.sel_u32(is2, e[2], e[3]);
        let d123 = self.sel_u32(is1, e[1], d23);
        let dw = self.sel_u32(is0, e[0], d123);
        let byte_in_dw = self.op2(OP_BITWISE_AND, self.ty_u32, i_phi, c3);
        let sh = self.shl_const(byte_in_dw, 3);
        let byte_val = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, dw, sh);
        let i64 = self.zext64(i_phi);
        let va = self.op2(OP_I_ADD, self.ty_u64, addr, i64);
        let host = self.translate_guest_va_store(va);
        self.store_psb_u8(host, byte_val);
        self.body.push(inst(OP_BRANCH, &[lbl_cont]));

        self.body.push(inst(OP_LABEL, &[lbl_cont]));
        self.body
            .push(inst(OP_I_ADD, &[self.ty_u32, i_next, i_phi, c1]));
        self.body.push(inst(OP_BRANCH, &[lbl_head]));

        self.body.push(inst(OP_LABEL, &[lbl_exit]));
    }

    /// Cold fallback for a typed-buffer store that straddles a non-contiguous page boundary
    /// (`avail_bytes < bytes`): `fn(pt, null, sink, addr, bytes, e0..e3) -> void`.
    fn get_or_create_typed_store_straddle_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.typed_store_straddle_fn {
            return fn_id;
        }
        let ty_fn = self.get_or_create_fn_type(
            self.ty_void,
            &[
                self.ty_u64,
                self.ty_u64,
                self.ty_u64,
                self.ty_u64,
                self.ty_u32,
                self.ty_u32,
                self.ty_u32,
                self.ty_u32,
                self.ty_u32,
            ],
        );
        let fn_id = self.id();
        let p_pt = self.id();
        let p_null = self.id();
        let p_sink = self.id();
        let p_addr = self.id();
        let p_bytes = self.id();
        let p_e = [self.id(), self.id(), self.id(), self.id()];
        let lbl_entry = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_fvars = std::mem::take(&mut self.func_vars);
        let saved_pt = self.val_page_table_bda;
        let saved_null = self.val_null_page_bda;
        let saved_sink = self.val_sink_page_bda;
        self.val_page_table_bda = p_pt;
        self.val_null_page_bda = p_null;
        self.val_sink_page_bda = p_sink;

        self.body.push(inst(OP_LABEL, &[lbl_entry]));
        self.emit_typed_store_straddle_loop(p_addr, p_bytes, p_e);
        self.body.push(inst(OP_RETURN, &[]));

        let mut fn_insts = Vec::with_capacity(self.body.len() + 13);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_void, fn_id, 0, ty_fn]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_pt]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_null]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_sink]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u64, p_addr]));
        fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, p_bytes]));
        for &pe in &p_e {
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[self.ty_u32, pe]));
        }
        let mut body_iter = self.body.drain(..);
        if let Some(lbl) = body_iter.next() {
            fn_insts.push(lbl);
        }
        fn_insts.extend(self.func_vars.drain(..));
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        self.body = saved_body;
        self.func_vars = saved_fvars;
        self.val_page_table_bda = saved_pt;
        self.val_null_page_bda = saved_null;
        self.val_sink_page_bda = saved_sink;
        self.resume_ssa_for_helper(saved_ssa);

        self.typed_store_straddle_fn = Some(fn_id);
        fn_id
    }

    /// Emit direct contiguous typed-buffer writes starting at host `base` (proven contiguous
    /// for at least `bytes` bytes via `CONTIG_RUN` or `!use_page_table`). Zero page-table lookups.
    fn emit_typed_store_direct(&mut self, base: u32, addr: u32, bytes: u32, e: &[u32]) {
        let c0 = self.const_u32(0);
        let c2 = self.const_u32(2);
        let full = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, bytes, c2);
        let rem = self.u32_and_const(bytes, 3);
        for (k, &ek) in e.iter().enumerate() {
            let ck = self.const_u32(k as u32);
            let go = self.op2(OP_U_LESS_THAN, self.ty_bool, ck, full);
            let (lbl_do, lbl_merge) = (self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_do]));
            let host = if k == 0 {
                base
            } else {
                let off = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, base, off)
            };
            self.store_psb_u32(host, ek);
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
        }
        let go_rem = self.u32_nonzero(rem);
        let (lbl_do, lbl_merge) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go_rem, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let full_bytes = self.shl_const(full, 2);
        let fb64 = self.zext64(full_bytes);
        let tail_host = self.op2(OP_I_ADD, self.ty_u64, base, fb64);
        let full_zero = self.op2(OP_I_EQUAL, self.ty_bool, full, c0);
        let val = self.sel_u32(full_zero, e[0], e[1]);
        let c1 = self.const_u32(1);
        let one_byte = self.op2(OP_I_EQUAL, self.ty_bool, rem, c1);
        let (lbl_b1, lbl_b2, lbl_bm) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_bm, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[one_byte, lbl_b1, lbl_b2]));
        self.body.push(inst(OP_LABEL, &[lbl_b1]));
        self.store_psb_u8(tail_host, val);
        self.body.push(inst(OP_BRANCH, &[lbl_bm]));
        self.body.push(inst(OP_LABEL, &[lbl_b2]));
        // `addr + full_bytes` has the same parity as `addr` (since `full_bytes` is a multiple of 4).
        let lo32 = self.u64_lo(addr);
        let odd = self.u32_and_const(lo32, 1);
        let even = self.op2(OP_I_EQUAL, self.ty_bool, odd, c0);
        let (lbl_ev, lbl_od, lbl_e2m) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_e2m, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[even, lbl_ev, lbl_od]));
        self.body.push(inst(OP_LABEL, &[lbl_ev]));
        self.store_psb_u16(tail_host, val);
        self.body.push(inst(OP_BRANCH, &[lbl_e2m]));
        self.body.push(inst(OP_LABEL, &[lbl_od]));
        self.store_psb_u8(tail_host, val);
        let c1_64 = self.const_u64(1);
        let tail_host1 = self.op2(OP_I_ADD, self.ty_u64, tail_host, c1_64);
        let c8 = self.const_u32(8);
        let hi_byte = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, val, c8);
        self.store_psb_u8(tail_host1, hi_byte);
        self.body.push(inst(OP_BRANCH, &[lbl_e2m]));
        self.body.push(inst(OP_LABEL, &[lbl_e2m]));
        self.body.push(inst(OP_BRANCH, &[lbl_bm]));
        self.body.push(inst(OP_LABEL, &[lbl_bm]));
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Load `need_dw` little-endian dwords starting at `addr`, fast-pathing 4-byte-aligned addresses
    /// to avoid reading an extra dword + shift-join.
    fn load_typed_dwords_const(&mut self, addr: u32, need_dw: u32) -> Vec<u32> {
        let c0 = self.const_u32(0);
        let lo32 = self.u64_lo(addr);
        let misalign = self.u32_and_const(lo32, 3);
        let addr_aligned = self.op2(OP_I_EQUAL, self.ty_bool, misalign, c0);
        let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[addr_aligned, lbl_fast, lbl_slow]));

        self.body.push(inst(OP_LABEL, &[lbl_fast]));
        let fast = self.load_guest_dwords(addr, need_dw);
        let pred_fast = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_slow]));
        let (aligned, sh) = self.typed_align(addr);
        let raw = self.load_guest_dwords_chunk_safe(aligned, need_dw + 1);
        let c32 = self.const_u32(32);
        let up = self.op2(OP_I_SUB, self.ty_u32, c32, sh);
        let mut slow = Vec::with_capacity(need_dw as usize);
        for k in 0..need_dw as usize {
            let lo = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw[k], sh);
            let hi = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw[k + 1], up);
            slow.push(self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi));
        }
        let pred_slow = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));

        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        let mut out = Vec::with_capacity(need_dw as usize);
        for (fv, sv) in fast.into_iter().zip(slow) {
            let r = self.id();
            self.body
                .push(inst(OP_PHI, &[self.ty_u32, r, fv, pred_fast, sv, pred_slow]));
            out.push(r);
        }
        out
    }

    /// True if a compile-time constant typed format `(class, num)` is supported by the specialized
    /// constant-format decoder/encoder without falling back to the dynamic path.
    fn const_typed_fmt_supported(class: u32, num: u32) -> bool {
        match num {
            TYPED_UINT | TYPED_SINT => true,
            TYPED_UNORM => matches!(class, TYPED_W8 | TYPED_W16 | TYPED_PACKED),
            TYPED_SNORM => matches!(class, TYPED_W8 | TYPED_W16),
            TYPED_FLOAT => matches!(class, TYPED_W32 | TYPED_W16 | TYPED_PACKED),
            _ => false,
        }
    }

    /// Specialized `buffer_load_format_*` when descriptor dword 3 (`d3`) is a compile-time constant
    /// in `sgpr_consts`. Emits only the exact format conversion needed (zero unused format ops).
    fn try_emit_mubuf_load_format_const(
        &mut self,
        op: MubufOp,
        vdata: u8,
        d3: u32,
        addr: u32,
    ) -> bool {
        let n = op.format_components() as u32;
        let d16 = op.is_d16();
        let typed = (d3 & TYPED_VALID) != 0;
        let class = d3 & 3;
        let ncomp = ((d3 >> 2) & 3) + 1;
        let num = (d3 >> 4) & 7;
        let is_flt = num >= TYPED_UNORM;
        if typed && !Self::const_typed_fmt_supported(class, num) {
            return false;
        }

        if !typed {
            let need_dw = if d16 { n.div_ceil(2) } else { n };
            let d = self.load_typed_dwords_const(addr, need_dw);
            if d16 {
                for r in 0..need_dw {
                    let reg = if 2 * r + 1 < n {
                        d[r as usize]
                    } else {
                        self.u32_and_const(d[r as usize], 0xFFFF)
                    };
                    self.set_vgpr_typed(vdata.wrapping_add(r as u8), reg);
                }
            } else {
                for (c, &v) in d.iter().enumerate() {
                    self.set_vgpr_typed(vdata.wrapping_add(c as u8), v);
                }
            }
            return true;
        }

        let elem_bytes = if class == TYPED_PACKED { 4 } else { ncomp << class };
        let used_comps = n.min(ncomp);
        let d: Vec<u32> = if elem_bytes <= 3 {
            vec![self.load_sub_dword(addr, elem_bytes as u8, false)]
        } else if elem_bytes == 4 {
            self.load_typed_dwords_const(addr, 1)
        } else {
            let need_dw = match class {
                TYPED_W32 => used_comps,
                TYPED_W16 => used_comps.div_ceil(2),
                _ => 1,
            };
            self.load_typed_dwords_const(addr, need_dw)
        };

        let mut vals = Vec::with_capacity(n as usize);
        for c in 0..n {
            if c >= ncomp {
                let dflt = if d16 {
                    if c == 3 {
                        if is_flt { 0x3C00 } else { 1 }
                    } else {
                        0
                    }
                } else if c == 3 {
                    if is_flt { 1.0f32.to_bits() } else { 1 }
                } else {
                    0
                };
                vals.push(self.const_u32(dflt));
                continue;
            }
            let (raw, width) = match class {
                TYPED_W32 => (d[c as usize], 32u32),
                TYPED_W16 => {
                    let h = self.shr_const(d[(c / 2) as usize], 16 * (c % 2));
                    (self.u32_and_const(h, 0xFFFF), 16u32)
                }
                TYPED_W8 => {
                    let b = self.shr_const(d[0], 8 * c);
                    (self.u32_and_const(b, 0xFF), 8u32)
                }
                TYPED_PACKED if num == TYPED_FLOAT => match c {
                    0 => (self.u32_and_const(d[0], 0x7FF), 11u32),
                    1 => {
                        let s = self.shr_const(d[0], 11);
                        (self.u32_and_const(s, 0x7FF), 11u32)
                    }
                    2 => (self.shr_const(d[0], 22), 10u32),
                    _ => (self.const_u32(0), 11u32),
                },
                TYPED_PACKED => {
                    let p = self.shr_const(d[0], 10 * c);
                    let (mask, w) = if c == 3 { (3, 2) } else { (0x3FF, 10) };
                    (self.u32_and_const(p, mask), w)
                }
                _ => unreachable!(),
            };
            let t = match num {
                TYPED_UINT => raw,
                TYPED_SINT => {
                    if width == 32 {
                        raw
                    } else {
                        let up = self.const_u32(32 - width);
                        let shl = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, up);
                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, shl, up)
                    }
                }
                TYPED_UNORM => {
                    let inv = match (class, c) {
                        (TYPED_W16, _) => 1.0f32 / 65535.0,
                        (TYPED_W8, _) => 1.0f32 / 255.0,
                        (TYPED_PACKED, 3) => 1.0f32 / 3.0,
                        _ => 1.0f32 / 1023.0,
                    };
                    let fu = self.op1(OP_CONVERT_U_TO_F, self.ty_f32, raw);
                    let c_inv = self.const_f32(inv);
                    let un = self.op2(OP_F_MUL, self.ty_f32, fu, c_inv);
                    self.bitcast_u32(un)
                }
                TYPED_SNORM => {
                    let up = self.const_u32(32 - width);
                    let shl = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw, up);
                    let sext = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, shl, up);
                    let inv = if class == TYPED_W16 { 1.0f32 / 32767.0 } else { 1.0f32 / 127.0 };
                    let fs = self.op1(OP_CONVERT_S_TO_F, self.ty_f32, sext);
                    let c_inv = self.const_f32(inv);
                    let sn = self.op2(OP_F_MUL, self.ty_f32, fs, c_inv);
                    let neg1 = self.const_f32(-1.0);
                    let sn = self.glsl(self.ty_f32, GLSL_NMAX, &[sn, neg1]);
                    self.bitcast_u32(sn)
                }
                TYPED_FLOAT => match class {
                    TYPED_W32 => raw,
                    TYPED_W16 => {
                        let f = self.f16_to_f32(raw);
                        self.bitcast_u32(f)
                    }
                    TYPED_PACKED => {
                        let small = self.shl_const(raw, if c == 2 { 5 } else { 4 });
                        let f = self.f16_to_f32(small);
                        self.bitcast_u32(f)
                    }
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            };
            let v = if d16 {
                if is_flt {
                    let fv = self.bitcast_f32(t);
                    self.f32_to_f16(fv)
                } else {
                    self.u32_and_const(t, 0xFFFF)
                }
            } else {
                t
            };
            vals.push(v);
        }

        if d16 {
            for r in 0..n.div_ceil(2) {
                let lo = vals[(2 * r) as usize];
                let reg = match vals.get((2 * r + 1) as usize) {
                    Some(&hi) => {
                        let up = self.shl_const(hi, 16);
                        self.op2(OP_BITWISE_OR, self.ty_u32, lo, up)
                    }
                    None => lo,
                };
                self.set_vgpr_typed(vdata.wrapping_add(r as u8), reg);
            }
        } else {
            for (c, v) in vals.into_iter().enumerate() {
                self.set_vgpr_typed(vdata.wrapping_add(c as u8), v);
            }
        }
        true
    }

    /// Specialized `buffer_store_format_*` when descriptor dword 3 (`d3`) is a compile-time constant
    /// in `sgpr_consts`. Emits only the exact component encoding and fixed-width store.
    fn try_emit_mubuf_store_format_const(
        &mut self,
        op: MubufOp,
        d3: u32,
        addr: u32,
        data: &[u32],
    ) -> bool {
        let n = op.format_components() as u32;
        let d16 = op.is_d16();
        let typed = (d3 & TYPED_VALID) != 0;
        let class = d3 & 3;
        let ncomp = ((d3 >> 2) & 3) + 1;
        let num = (d3 >> 4) & 7;
        let is_flt = num >= TYPED_UNORM;
        if typed && !Self::const_typed_fmt_supported(class, num) {
            return false;
        }
        let c0 = self.const_u32(0);

        let (elem_bytes, e): (u32, [u32; 4]) = if !typed {
            let bytes = if d16 { 2 * n } else { 4 * n };
            let e = std::array::from_fn(|k| if k < data.len() { data[k] } else { c0 });
            (bytes, e)
        } else {
            let bytes = if class == TYPED_PACKED { 4 } else { ncomp << class };
            let active_comps = if class == TYPED_PACKED {
                if num == TYPED_FLOAT { 3 } else { 4 }
            } else {
                ncomp
            };
            let mut r = [c0; 4];
            for c in 0..active_comps {
                if c >= n {
                    // Encoding `0u32` (`0.0f32`) produces `0` in every typed format.
                    continue;
                }
                let v = if d16 {
                    let h = self.shr_const(data[(c / 2) as usize], 16 * (c % 2));
                    let h = self.u32_and_const(h, 0xFFFF);
                    if is_flt {
                        let fl = self.f16_to_f32(h);
                        self.bitcast_u32(fl)
                    } else if num == TYPED_SINT {
                        let c16 = self.const_u32(16);
                        let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, h, c16);
                        self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c16)
                    } else {
                        h
                    }
                } else {
                    data[c as usize]
                };
                r[c as usize] = match num {
                    TYPED_UINT | TYPED_SINT => {
                        let mask = match class {
                            TYPED_W32 => u32::MAX,
                            TYPED_W16 => 0xFFFF,
                            TYPED_W8 => 0xFF,
                            TYPED_PACKED => if c == 3 { 3 } else { 0x3FF },
                            _ => unreachable!(),
                        };
                        if mask == u32::MAX { v } else { self.u32_and_const(v, mask) }
                    }
                    TYPED_UNORM => {
                        let fv = self.bitcast_f32(v);
                        let (f0, f1, half) =
                            (self.const_f32(0.0), self.const_f32(1.0), self.const_f32(0.5));
                        let maxu = self.const_f32(match (class, c) {
                            (TYPED_W16, _) => 65535.0,
                            (TYPED_W8, _) => 255.0,
                            (TYPED_PACKED, 3) => 3.0,
                            _ => 1023.0,
                        });
                        let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[fv, f0, f1]);
                        let sc = self.op2(OP_F_MUL, self.ty_f32, cl, maxu);
                        let sc = self.op2(OP_F_ADD, self.ty_f32, sc, half);
                        self.op1(OP_CONVERT_F_TO_U, self.ty_u32, sc)
                    }
                    TYPED_SNORM => {
                        let fv = self.bitcast_f32(v);
                        let (fm1, f1) = (self.const_f32(-1.0), self.const_f32(1.0));
                        let (maxs_val, mask) = if class == TYPED_W16 {
                            (32767.0f32, 0xFFFFu32)
                        } else {
                            (127.0f32, 0xFFu32)
                        };
                        let maxs = self.const_f32(maxs_val);
                        let cl = self.glsl(self.ty_f32, GLSL_NCLAMP, &[fv, fm1, f1]);
                        let sc = self.op2(OP_F_MUL, self.ty_f32, cl, maxs);
                        let sc = self.glsl(self.ty_f32, GLSL_ROUND_EVEN, &[sc]);
                        let si = self.op1(OP_CONVERT_F_TO_S, self.ty_u32, sc);
                        self.u32_and_const(si, mask)
                    }
                    TYPED_FLOAT => match class {
                        TYPED_W32 => v,
                        TYPED_W16 => {
                            let fv = self.bitcast_f32(v);
                            self.f32_to_f16(fv)
                        }
                        TYPED_PACKED => {
                            let fv = self.bitcast_f32(v);
                            let f0 = self.const_f32(0.0);
                            let pos = self.glsl(self.ty_f32, GLSL_NMAX, &[fv, f0]);
                            let hp = self.f32_to_f16(pos);
                            self.shr_const(hp, if c == 2 { 5 } else { 4 })
                        }
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
            }
            let e = match class {
                TYPED_W32 => r,
                TYPED_W16 => {
                    let e0 = if ncomp >= 2 {
                        let hi = self.shl_const(r[1], 16);
                        self.op2(OP_BITWISE_OR, self.ty_u32, r[0], hi)
                    } else {
                        r[0]
                    };
                    let e1 = if ncomp >= 4 {
                        let hi = self.shl_const(r[3], 16);
                        self.op2(OP_BITWISE_OR, self.ty_u32, r[2], hi)
                    } else if ncomp == 3 {
                        r[2]
                    } else {
                        c0
                    };
                    [e0, e1, c0, c0]
                }
                TYPED_W8 => {
                    let mut acc = r[0];
                    for k in 1..ncomp as usize {
                        let sh = self.shl_const(r[k], 8 * k as u32);
                        acc = self.op2(OP_BITWISE_OR, self.ty_u32, acc, sh);
                    }
                    [acc, c0, c0, c0]
                }
                TYPED_PACKED => {
                    let e0 = if num == TYPED_FLOAT {
                        let a = self.shl_const(r[1], 11);
                        let b = self.shl_const(r[2], 22);
                        let ab = self.op2(OP_BITWISE_OR, self.ty_u32, a, b);
                        self.op2(OP_BITWISE_OR, self.ty_u32, r[0], ab)
                    } else {
                        let mut acc = r[0];
                        for k in 1..4usize {
                            let sh = self.shl_const(r[k], 10 * k as u32);
                            acc = self.op2(OP_BITWISE_OR, self.ty_u32, acc, sh);
                        }
                        acc
                    };
                    [e0, c0, c0, c0]
                }
                _ => unreachable!(),
            };
            (bytes, e)
        };

        match elem_bytes {
            1 | 2 | 3 => self.store_sub_dword(addr, elem_bytes as u8, e[0]),
            4 | 8 | 12 | 16 => {
                let dwords = (elem_bytes / 4) as usize;
                self.store_guest_dwords(addr, &e[..dwords]);
            }
            6 => {
                self.store_guest_dwords(addr, &e[..1]);
                let c4 = self.const_u64(4);
                let va4 = self.op2(OP_I_ADD, self.ty_u64, addr, c4);
                self.store_sub_dword(va4, 2, e[1]);
            }
            _ => return false,
        }
        true
    }

    /// `buffer_load_format_*` and its `d16` forms (caller is inside the lane branch).
    pub(super) fn emit_mubuf_load_format(&mut self, op: MubufOp, vdata: u8, srsrc: u8, addr: u32) {
        if self.fast_codegen
            && let Some(const_d3) = self.sgpr_consts.get(&srsrc.wrapping_add(3)).copied()
            && self.try_emit_mubuf_load_format_const(op, vdata, const_d3, addr)
        {
            return;
        }
        let n = op.format_components() as u32;
        let (d3, f) = self.typed_fmt(srsrc);
        let c0 = self.const_u32(0);

        if self.fast_codegen && !op.is_d16() {
            // Fast path for 4-byte-aligned raw/untyped or 32-bit typed buffers (`R32/RG32/RGB32/RGBA32`,
            // which `resource.rs` only ever creates as UINT/SINT/FLOAT — never UNORM/SNORM):
            // loads exactly `n` dwords (1 dword with zero straddle branch for `LoadFormatX`) and skips
            // the entire 8/16/packed format decoder. General/packed path calls a shared module helper.
            let not_typed = self.op1(OP_LOGICAL_NOT, self.ty_bool, f.typed);
            let is_w32_or_raw = self.op2(OP_LOGICAL_OR, self.ty_bool, not_typed, f.is32);
            let lo32 = self.u64_lo(addr);
            let misalign = self.u32_and_const(lo32, 3);
            let addr_aligned = self.op2(OP_I_EQUAL, self.ty_bool, misalign, c0);
            let take_fast = self.op2(OP_LOGICAL_AND, self.ty_bool, is_w32_or_raw, addr_aligned);

            let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[take_fast, lbl_fast, lbl_slow]));

            // Fast branch: direct `n`-dword load, zero format conversion.
            self.body.push(inst(OP_LABEL, &[lbl_fast]));
            let raw_fast = self.load_guest_dwords_chunk_safe(addr, n);
            for (c, &rv) in raw_fast.iter().enumerate() {
                let c = c as u32;
                let v = if c == 0 {
                    // `ncomp` is always `1..=4`, so component 0 is always present.
                    rv
                } else {
                    let cc = self.const_u32(c);
                    let in_ncomp = self.op2(OP_U_LESS_THAN, self.ty_bool, cc, f.ncomp);
                    let present = self.op2(OP_LOGICAL_OR, self.ty_bool, not_typed, in_ncomp);
                    let dflt = if c == 3 {
                        let one_i = self.const_u32(1);
                        let one_f = self.const_u32(1.0f32.to_bits());
                        self.sel_u32(f.is_flt, one_f, one_i)
                    } else {
                        c0
                    };
                    self.sel_u32(present, rv, dflt)
                };
                self.set_vgpr_typed(vdata.wrapping_add(c as u8), v);
            }
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));

            // General branch: call shared per-module helper (avoids inlining ~100 insns per site).
            self.body.push(inst(OP_LABEL, &[lbl_slow]));
            let (fn_id, ty_arr) = self.get_or_create_typed_load_slow_fn(n, false);
            let res = self.id();
            self.body.push(inst(
                OP_FUNCTION_CALL,
                &[ty_arr, res, fn_id, self.val_page_table_bda, addr, d3],
            ));
            for c in 0..n {
                let v = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, v, res, c]));
                self.set_vgpr_typed(vdata.wrapping_add(c as u8), v);
            }
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
            return;
        }

        if self.fast_codegen && op.is_d16() {
            let (fn_id, ty_arr) = self.get_or_create_typed_load_slow_fn(n, true);
            let res = self.id();
            self.body.push(inst(
                OP_FUNCTION_CALL,
                &[ty_arr, res, fn_id, self.val_page_table_bda, addr, d3],
            ));
            for r in 0..n.div_ceil(2) {
                let reg = self.id();
                self.body
                    .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, reg, res, r]));
                self.set_vgpr_typed(vdata.wrapping_add(r as u8), reg);
            }
            return;
        }

        let (aligned, sh) = self.typed_align(addr);
        // One dword more than the components need, so an element that does not start on a
        // dword boundary is still read whole.
        let raw = self.load_guest_dwords_chunk_safe(aligned, n + 1);
        let c32 = self.const_u32(32);
        let is_aligned = self.op2(OP_I_EQUAL, self.ty_bool, sh, c0);
        let up = self.op2(OP_I_SUB, self.ty_u32, c32, sh);
        let mut d = Vec::with_capacity(n as usize);
        for k in 0..n as usize {
            let lo = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, raw[k], sh);
            let hi = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, raw[k + 1], up);
            let joined = self.op2(OP_BITWISE_OR, self.ty_u32, lo, hi);
            d.push(self.sel_u32(is_aligned, raw[k], joined));
        }
        let mut vals = Vec::with_capacity(n as usize);
        for c in 0..n {
            let t = self.typed_decode(&f, &d, c);
            let v = if op.is_d16() {
                // Registers hold halves: float types as f16, integers truncated. An untyped
                // descriptor reads raw halves.
                let fv = self.bitcast_f32(t);
                let th = self.f32_to_f16(fv);
                let ti = self.u32_and_const(t, 0xFFFF);
                let tv = self.sel_u32(f.is_flt, th, ti);
                let h = self.shr_const(d[(c / 2) as usize], 16 * (c % 2));
                let raw = self.u32_and_const(h, 0xFFFF);
                self.sel_u32(f.typed, tv, raw)
            } else {
                self.sel_u32(f.typed, t, d[c as usize])
            };
            vals.push(v);
        }
        if op.is_d16() {
            for r in 0..n.div_ceil(2) {
                let lo = vals[(2 * r) as usize];
                let reg = match vals.get((2 * r + 1) as usize) {
                    Some(&hi) => {
                        let up = self.shl_const(hi, 16);
                        self.op2(OP_BITWISE_OR, self.ty_u32, lo, up)
                    }
                    None => lo,
                };
                self.set_vgpr_typed(vdata.wrapping_add(r as u8), reg);
            }
        } else {
            for (c, v) in vals.into_iter().enumerate() {
                self.set_vgpr_typed(vdata.wrapping_add(c as u8), v);
            }
        }
    }

    fn set_vgpr_typed(&mut self, v: u8, val: u32) {
        if let Some(&var) = self.vgpr_vars.get(&v) {
            self.store_var(var, val);
            self.replicate_to_shadows(v, var);
        }
    }

    /// `buffer_store_format_*` and its `d16` forms (caller is inside the lane branch; `data`
    /// = the data registers, read before the branch).
    pub(super) fn emit_mubuf_store_format(&mut self, op: MubufOp, srsrc: u8, addr: u32, data: &[u32]) {
        if self.fast_codegen
            && let Some(const_d3) = self.sgpr_consts.get(&srsrc.wrapping_add(3)).copied()
            && self.try_emit_mubuf_store_format_const(op, const_d3, addr, data)
        {
            return;
        }
        let n = op.format_components() as u32;
        let d16 = op.is_d16();
        let (d3, f) = self.typed_fmt(srsrc);
        let c0 = self.const_u32(0);

        let (bytes, e): (u32, Vec<u32>) = if self.fast_codegen && !d16 {
            // Fast path for raw/untyped or 32-bit typed views: skip the 4-component format
            // encoder completely and call the shared per-module encoder only on the cold branch.
            let not_typed = self.op1(OP_LOGICAL_NOT, self.ty_bool, f.typed);
            let is_w32_or_raw = self.op2(OP_LOGICAL_OR, self.ty_bool, not_typed, f.is32);
            let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[is_w32_or_raw, lbl_fast, lbl_slow]));

            self.body.push(inst(OP_LABEL, &[lbl_fast]));
            let c_n = self.const_u32(n);
            let full_fast = self.sel_u32(f.typed, f.ncomp, c_n);
            let bytes_fast = self.shl_const(full_fast, 2);
            let e_fast: [u32; 4] = std::array::from_fn(|k| {
                if k < data.len() { data[k] } else { c0 }
            });
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_slow]));
            let (bytes_slow, e_slow) = self.call_typed_encode_fn(n, false, d3, data);
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_merge]));
            let bytes_phi = self.id();
            self.body.push(inst(
                OP_PHI,
                &[self.ty_u32, bytes_phi, bytes_fast, lbl_fast, bytes_slow, lbl_slow],
            ));
            let mut e_phi = Vec::with_capacity(4);
            for k in 0..4 {
                let p = self.id();
                self.body.push(inst(
                    OP_PHI,
                    &[self.ty_u32, p, e_fast[k], lbl_fast, e_slow[k], lbl_slow],
                ));
                e_phi.push(p);
            }
            (bytes_phi, e_phi)
        } else if self.fast_codegen && d16 {
            self.call_typed_encode_fn(n, true, d3, data)
        } else {
            self.typed_encode_packed(&f, n, d16, data, c0)
        };

        // Under `fast_codegen`, issue ONE `store_page_entry_with_run(addr)` lookup (instead of 6
        // separate per-dword/tail `translate_guest_va_store` calls) and write directly when
        // `avail_bytes >= bytes` (guaranteed true even across 64 KiB page boundaries when `CONTIG_RUN >= 1`).
        if self.fast_codegen {
            if !self.opts.use_page_table {
                self.emit_typed_store_direct(addr, addr, bytes, &e);
                return;
            }
            if self.sparse_va {
                let host = self.translate_sparse_va_dyn_sized(addr, bytes);
                self.emit_typed_store_direct(host, addr, bytes, &e);
                return;
            }
            let (lo, avail_bytes, off32) = self.store_page_entry_with_run(addr);
            let fits = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, avail_bytes, bytes);
            let (lbl_fast, lbl_slow, lbl_merge) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[fits, lbl_fast, lbl_slow]));

            self.body.push(inst(OP_LABEL, &[lbl_fast]));
            let off64 = self.zext64(off32);
            let base = self.op2(OP_I_ADD, self.ty_u64, lo, off64);
            self.emit_typed_store_direct(base, addr, bytes, &e);
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_slow]));
            if !self.emit_diag && self.val_null_page_bda != 0 && self.val_sink_page_bda != 0 {
                let fn_id = self.get_or_create_typed_store_straddle_fn();
                let call_res = self.id();
                self.body.push(inst(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_void,
                        call_res,
                        fn_id,
                        self.val_page_table_bda,
                        self.val_null_page_bda,
                        self.val_sink_page_bda,
                        addr,
                        bytes,
                        e[0],
                        e[1],
                        e[2],
                        e[3],
                    ],
                ));
            } else {
                self.emit_typed_store_straddle_loop(addr, bytes, [e[0], e[1], e[2], e[3]]);
            }
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
            return;
        }

        let c2 = self.const_u32(2);
        let full = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, bytes, c2);
        let rem = self.u32_and_const(bytes, 3);
        for (k, &ek) in e.iter().enumerate() {
            let ck = self.const_u32(k as u32);
            let go = self.op2(OP_U_LESS_THAN, self.ty_bool, ck, full);
            let (lbl_do, lbl_merge) = (self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_do]));
            let va = if k == 0 {
                addr
            } else {
                let off = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, addr, off)
            };
            let host = if self.sparse_va {
                self.translate_sparse_va_sized(va, 4)
            } else {
                self.translate_guest_va_store(va)
            };
            self.store_psb_u32(host, ek);
            self.body.push(inst(OP_BRANCH, &[lbl_merge]));
            self.body.push(inst(OP_LABEL, &[lbl_merge]));
        }

        // Tail of 1 or 2 bytes (an 8 / 16-bit element, or the third half of a d16 triple):
        // under `fast_codegen`, emit native 8-bit / 16-bit `PhysicalStorageBuffer` stores
        // (`global_store_b8` / `global_store_b16`) instead of dual atomic AND/OR CAS spin loops.
        let go = self.u32_nonzero(rem);
        let (lbl_do, lbl_merge) = (self.id(), self.id());
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body.push(inst(OP_BRANCH_CONDITIONAL, &[go, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));
        let full_bytes = self.shl_const(full, 2);
        let fb64 = self.zext64(full_bytes);
        let va = self.op2(OP_I_ADD, self.ty_u64, addr, fb64);
        let full_zero = self.op2(OP_I_EQUAL, self.ty_bool, full, c0);
        let val = self.sel_u32(full_zero, e[0], e[1]);
        let c1 = self.const_u32(1);
        let one_byte = self.op2(OP_I_EQUAL, self.ty_bool, rem, c1);
        if self.fast_codegen {
            let (lbl_b1, lbl_b2, lbl_bm) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_bm, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[one_byte, lbl_b1, lbl_b2]));
            self.body.push(inst(OP_LABEL, &[lbl_b1]));
            self.store_sub_dword(va, 1, val);
            self.body.push(inst(OP_BRANCH, &[lbl_bm]));
            self.body.push(inst(OP_LABEL, &[lbl_b2]));
            self.store_sub_dword(va, 2, val);
            self.body.push(inst(OP_BRANCH, &[lbl_bm]));
            self.body.push(inst(OP_LABEL, &[lbl_bm]));
        } else {
            let (aligned, sh) = self.typed_align(va);
            let host = self.translate_guest_va_store(aligned);
            let ptr = self.psb_u32_ptr(host);
            let (m8, m16) = (self.const_u32(0xFF), self.const_u32(0xFFFF));
            let low = self.sel_u32(one_byte, m8, m16);
            let field = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, low, sh);
            let keep = self.op1(OP_NOT, self.ty_u32, field);
            let v = self.op2(OP_BITWISE_AND, self.ty_u32, val, low);
            let placed = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, v, sh);
            let (c_dev, c_sem) = (self.const_u32(SCOPE_DEVICE), self.const_u32(SEM_NONE));
            let old = self.id();
            self.body.push(inst(OP_ATOMIC_AND, &[self.ty_u32, old, ptr, c_dev, c_sem, keep]));
            let old = self.id();
            self.body.push(inst(OP_ATOMIC_OR, &[self.ty_u32, old, ptr, c_dev, c_sem, placed]));
        }
        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
    }

    /// Encode and pack up to 4 typed-buffer components into `(byte_len, [e0, e1, e2, e3])`.
    fn typed_encode_packed(
        &mut self,
        f: &TypedFmt,
        n: u32,
        d16: bool,
        data: &[u32],
        c0: u32,
    ) -> (u32, Vec<u32>) {
        let mut r = Vec::with_capacity(4);
        for c in 0..4u32 {
            let v = if c >= n {
                c0
            } else if d16 {
                // Halves in the registers: expand to the 32-bit register form first.
                let h = self.shr_const(data[(c / 2) as usize], 16 * (c % 2));
                let h = self.u32_and_const(h, 0xFFFF);
                let fl = self.f16_to_f32(h);
                let fl = self.bitcast_u32(fl);
                let c16 = self.const_u32(16);
                let up = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, h, c16);
                let sx = self.op2(OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, up, c16);
                let is_sint = self.typed_num_is(f, TYPED_SINT);
                let iv = self.sel_u32(is_sint, sx, h);
                self.sel_u32(f.is_flt, fl, iv)
            } else {
                data[c as usize]
            };
            r.push(self.typed_encode(f, v, c));
        }
        let or = |s: &mut Self, a: u32, b: u32| s.op2(OP_BITWISE_OR, s.ty_u32, a, b);
        let pack = |s: &mut Self, r: &[u32], step: u32, from: usize, count: usize| {
            let mut acc = r[from];
            for k in 1..count {
                let sh = s.shl_const(r[from + k], step * k as u32);
                acc = or(s, acc, sh);
            }
            acc
        };
        let e0_8 = pack(self, &r, 8, 0, 4);
        let e0_16 = pack(self, &r, 16, 0, 2);
        let e1_16 = pack(self, &r, 16, 2, 2);
        let p10 = pack(self, &r, 10, 0, 4);
        let p11 = {
            let a = self.shl_const(r[1], 11);
            let b = self.shl_const(r[2], 22);
            let ab = or(self, a, b);
            or(self, r[0], ab)
        };
        let is_float = self.typed_num_is(f, TYPED_FLOAT);
        let e0_p = self.sel_u32(is_float, p11, p10);
        let te0 = self.typed_by_class(f, r[0], e0_16, e0_8, e0_p);
        let te1 = self.sel_u32(f.is32, r[1], e1_16);
        // Element bytes: packed 4, else components << class.
        let wide = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, f.ncomp, f.class);
        let c4 = self.const_u32(4);
        let c3 = self.const_u32(TYPED_PACKED);
        let is_packed = self.op2(OP_I_EQUAL, self.ty_bool, f.class, c3);
        let tbytes = self.sel_u32(is_packed, c4, wide);

        // An untyped descriptor stores the registers as they are (dwords, or halves for d16).
        let legacy_bytes = self.const_u32(if d16 { 2 * n } else { 4 * n });
        let bytes = self.sel_u32(f.typed, tbytes, legacy_bytes);
        let regs = data.len();
        let e: Vec<u32> = [te0, te1, r[2], r[3]]
            .into_iter()
            .enumerate()
            .map(|(k, t)| {
                let l = if k < regs { data[k] } else { c0 };
                self.sel_u32(f.typed, t, l)
            })
            .collect();
        (bytes, e)
    }
}
