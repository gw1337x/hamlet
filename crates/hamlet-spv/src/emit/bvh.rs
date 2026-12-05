//! Clean-room RDNA 2 single-node BVH4 intersection lowering (`image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`) via safe page-table BDA loads and pure SPIR-V math.
//!
//! Emits a single module-local SPIR-V helper function on demand (ZERO bytes/types/IDs are
//! emitted for shaders that do not contain `MimgOp::BvhIntersectRay` / `Bvh64IntersectRay`).
//!
//! Public AMD RDNA 2 ISA semantics:
//! - `BvhIntersectRay` (32-bit `node_ptr`):
//!   `base_va = (((srsrc[1] & 0xFF) << 32) | srsrc[0]) << 8`
//!   `node_addr = base_va + ((node_ptr >> 3) << 6)`, `node_type = node_ptr & 7`
//! - `Bvh64IntersectRay` (64-bit `node_ptr_64`):
//!   `base_va = (((srsrc[1] & 0xFF) << 32) | srsrc[0]) << 8` (0 in standard 64-bit traversal)
//!   `node_addr = base_va + ((node_ptr_64 >> 3) << 6)`, `node_type = node_ptr_64 & 7`
//! - `srsrc[1][31]` = `box_sort_en`, `srsrc[3][22:21]` = `box_sort_heuristic`
//!   (`0` = closest, `1` = largest, `2` = closest midpoint, `3` = unsorted).
//! - Node types:
//!   - `0..=3`: Triangle leaf node (64 B: vertices `v0..v3` at `+0..+48`, optional `v4` at `+48..+60`).
//!     Returns `(t_num, t_den, u_num, v_num)` on hit (with `t = t_num/t_den`, `u = u_num/t_den`,
//!     `v = v_num/t_den`, `t_den > 0` for front-facing), or `(+Inf, 1.0, 0.0, 0.0)` on miss.
//!   - `4`: Box16 internal node (64 B: `children[4]` at `+0..+16`, 4x fp16 AABB at `+16..+64`).
//!   - `5`: Box32 internal node (128 B: `children[4]` at `+0..+16`, 4x fp32 AABB at `+16..+112`).
//!     Box nodes return 4 child pointers (sorted when `box_sort_en != 0`) with `0xFFFF_FFFF` for misses.
//!   - `6` (Instance), `7` (Invalid), null/unmapped page: return `[0xFFFF_FFFF; 4]` (or triangle miss).

use super::*;
use hamlet_rdna::{MimgInst, MimgOp};

const BVH_INVALID_NODE: u32 = 0xFFFF_FFFF;
const F32_POS_INF_BITS: u32 = 0x7F80_0000;
const F32_ONE_BITS: u32 = 0x3F80_0000;

impl SpvBuilder {
    /// Emit `MimgOp::BvhIntersectRay` or `MimgOp::Bvh64IntersectRay`.
    pub(super) fn emit_bvh_intersect_ray(
        &mut self,
        pc_bytes: u32,
        inst_ref: &Inst,
        m: &MimgInst,
    ) -> Result<(), EmitError> {
        if m.tfe || m.lwe || m.d16 {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let regs = m.address_registers();
        if regs.len() < m.address_dwords() as usize {
            return Err(unimplemented(pc_bytes, inst_ref));
        }
        let helper_fn = self.ensure_bvh_helper_fn();

        let active = self.emit_lane_active();
        let lbl_do = self.id();
        let lbl_merge = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[active, lbl_do, lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_do]));

        let c0_u32 = self.const_u32(0);
        let c1_u32 = self.const_u32(1);
        let c3_u32 = self.const_u32(3);
        let c7_u32 = self.const_u32(7);
        let c_inv_u32 = self.const_u32(BVH_INVALID_NODE);
        let c0_u64 = self.const_u64(0);
        let c3_u64 = self.const_u64(3);
        let c6_u64 = self.const_u64(6);
        let c8_u64 = self.const_u64(8);

        // Resource descriptor: base address (48-bit, 256B aligned) + box sort controls.
        let sr0 = self.read_sgpr(m.srsrc);
        let sr1 = self.read_sgpr(m.srsrc.wrapping_add(1));
        let sr3 = self.read_sgpr(m.srsrc.wrapping_add(3));
        let base_hi = self.u32_and_const(sr1, 0xFF);
        let base_256 = self.pack_u64(sr0, base_hi);
        let base_va = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, base_256, c8_u64);

        let c31 = self.const_u32(31);
        let box_sort_en = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, sr1, c31);
        let c21 = self.const_u32(21);
        let sh_heur = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, sr3, c21);
        let box_heuristic = self.u32_and_const(sh_heur, 3);

        // Node pointer -> (node_addr, node_type, is_invalid) + index of ray_extent in `regs`.
        let (node_addr, node_type, is_invalid, ext_idx) = match m.op {
            MimgOp::BvhIntersectRay => {
                let ptr32 = self.read_vgpr(regs[0]);
                let ntype = self.op2(OP_BITWISE_AND, self.ty_u32, ptr32, c7_u32);
                let chunk = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, ptr32, c3_u32);
                let chunk64 = self.zext64(chunk);
                let off64 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, chunk64, c6_u64);
                let addr = self.op2(OP_I_ADD, self.ty_u64, base_va, off64);
                let is_zero = self.op2(OP_I_EQUAL, self.ty_bool, ptr32, c0_u32);
                let is_all1 = self.op2(OP_I_EQUAL, self.ty_bool, ptr32, c_inv_u32);
                let bad = self.op2(OP_LOGICAL_OR, self.ty_bool, is_zero, is_all1);
                let bad_u32 = self.select(self.ty_u32, bad, c1_u32, c0_u32);
                (addr, ntype, bad_u32, 1usize)
            }
            MimgOp::Bvh64IntersectRay => {
                let lo = self.read_vgpr(regs[0]);
                let hi = self.read_vgpr(regs[1]);
                let ntype = self.op2(OP_BITWISE_AND, self.ty_u32, lo, c7_u32);
                let ptr64 = self.pack_u64(lo, hi);
                let shifted = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, ptr64, c3_u64);
                let off64 = self.op2(OP_SHIFT_LEFT_LOGICAL, self.ty_u64, shifted, c6_u64);
                let addr = self.op2(OP_I_ADD, self.ty_u64, base_va, off64);
                let is_zero = self.op2(OP_I_EQUAL, self.ty_bool, ptr64, c0_u64);
                let c_all1_64 = self.const_u64(u64::MAX);
                let is_all1 = self.op2(OP_I_EQUAL, self.ty_bool, ptr64, c_all1_64);
                let bad = self.op2(OP_LOGICAL_OR, self.ty_bool, is_zero, is_all1);
                let bad_u32 = self.select(self.ty_u32, bad, c1_u32, c0_u32);
                (addr, ntype, bad_u32, 2usize)
            }
            _ => unreachable!("only BVH ops reach emit_bvh_intersect_ray"),
        };

        let ray_extent = self.vgpr_f32_bvh(regs[ext_idx]);
        let ox = self.vgpr_f32_bvh(regs[ext_idx + 1]);
        let oy = self.vgpr_f32_bvh(regs[ext_idx + 2]);
        let oz = self.vgpr_f32_bvh(regs[ext_idx + 3]);
        let ray_origin = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v3f32, ray_origin, ox, oy, oz],
        ));

        let (dx, dy, dz, ix, iy, iz) = if m.a16 {
            let r0 = self.read_vgpr(regs[ext_idx + 4]);
            let r1 = self.read_vgpr(regs[ext_idx + 5]);
            let r2 = self.read_vgpr(regs[ext_idx + 6]);
            let p0 = self.unpack_half2x16(r0);
            let p1 = self.unpack_half2x16(r1);
            let p2 = self.unpack_half2x16(r2);
            (
                self.extract_f32(p0, 0),
                self.extract_f32(p0, 1),
                self.extract_f32(p1, 0),
                self.extract_f32(p1, 1),
                self.extract_f32(p2, 0),
                self.extract_f32(p2, 1),
            )
        } else {
            (
                self.vgpr_f32_bvh(regs[ext_idx + 4]),
                self.vgpr_f32_bvh(regs[ext_idx + 5]),
                self.vgpr_f32_bvh(regs[ext_idx + 6]),
                self.vgpr_f32_bvh(regs[ext_idx + 7]),
                self.vgpr_f32_bvh(regs[ext_idx + 8]),
                self.vgpr_f32_bvh(regs[ext_idx + 9]),
            )
        };
        let ray_dir = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v3f32, ray_dir, dx, dy, dz],
        ));
        let ray_inv_dir = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v3f32, ray_inv_dir, ix, iy, iz],
        ));

        let (pt_bda, zero_page) = if self.opts.use_page_table {
            let zp = if self.sparse_va { c0_u64 } else { self.val_zero_page };
            (self.val_page_table_bda, zp)
        } else {
            (c0_u64, c0_u64)
        };
        let result = self.id();
        self.body.push(inst(
            OP_FUNCTION_CALL,
            &[
                self.ty_v4u32,
                result,
                helper_fn,
                pt_bda,
                zero_page,
                node_addr,
                node_type,
                is_invalid,
                box_sort_en,
                box_heuristic,
                ray_extent,
                ray_origin,
                ray_dir,
                ray_inv_dir,
            ],
        ));

        for k in 0..4u32 {
            let lane = self.id();
            self.body.push(inst(
                OP_COMPOSITE_EXTRACT,
                &[self.ty_u32, lane, result, k],
            ));
            let reg = m.vdata.wrapping_add(k as u8);
            if let Some(&var) = self.vgpr_vars.get(&reg) {
                self.store_var(var, lane);
                self.replicate_to_shadows(reg, var);
            }
        }

        self.body.push(inst(OP_BRANCH, &[lbl_merge]));
        self.body.push(inst(OP_LABEL, &[lbl_merge]));
        Ok(())
    }

    fn vgpr_f32_bvh(&mut self, v: u8) -> u32 {
        let raw = self.read_vgpr(v);
        self.bitcast_f32(raw)
    }

    fn unpack_half2x16(&mut self, raw_u32: u32) -> u32 {
        let out = self.id();
        self.body.push(inst(
            OP_EXT_INST,
            &[
                self.ty_v2f32,
                out,
                self.glsl_ext,
                GLSL_UNPACK_HALF_2X16,
                raw_u32,
            ],
        ));
        out
    }

    fn extract_f32(&mut self, vec_id: u32, idx: u32) -> u32 {
        let out = self.id();
        self.body.push(inst(
            OP_COMPOSITE_EXTRACT,
            &[self.ty_f32, out, vec_id, idx],
        ));
        out
    }

    pub(super) fn current_block_label(&self) -> u32 {
        self.body
            .iter()
            .rev()
            .find(|w| (w[0] & 0xFFFF) == OP_LABEL as u32)
            .map(|w| w[1])
            .expect("current block must have a label")
    }

    /// Build the single module-local BVH4 node intersection helper function once per shader.
    fn ensure_bvh_helper_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.bvh_helper_fn {
            return fn_id;
        }

        let ty_fn = self.id();
        self.types_consts.push(inst(
            OP_TYPE_FUNCTION,
            &[
                ty_fn,
                self.ty_v4u32, // return
                self.ty_u64,   // page_table_bda
                self.ty_u64,   // zero_page
                self.ty_u64,   // node_addr
                self.ty_u32,   // node_type
                self.ty_u32,   // is_invalid
                self.ty_u32,   // box_sort_en
                self.ty_u32,   // box_heuristic
                self.ty_f32,   // ray_extent
                self.ty_v3f32, // ray_origin
                self.ty_v3f32, // ray_dir
                self.ty_v3f32, // ray_inv_dir
            ],
        ));

        let fn_id = self.id();
        self.bvh_helper_fn = Some(fn_id);

        let p_pt_bda = self.id();
        let p_zero_page = self.id();
        let p_node_addr = self.id();
        let p_node_type = self.id();
        let p_is_invalid = self.id();
        let p_box_sort_en = self.id();
        let p_box_heur = self.id();
        let p_ray_extent = self.id();
        let p_ray_origin = self.id();
        let p_ray_dir = self.id();
        let p_ray_inv_dir = self.id();

        let saved_ssa = self.suspend_ssa_for_helper();
        let saved_body = std::mem::take(&mut self.body);
        let saved_func_vars = std::mem::take(&mut self.func_vars);
        let saved_pt_bda = self.val_page_table_bda;
        self.val_page_table_bda = p_pt_bda;

        let lbl_entry = self.id();
        self.body.push(inst(OP_LABEL, &[lbl_entry]));

        // Common constants
        let c0_u32 = self.const_u32(0);
        let c1_u32 = self.const_u32(1);
        let c2_u32 = self.const_u32(2);
        let c4_u32 = self.const_u32(4);
        let c6_u32 = self.const_u32(6);
        let c_inv_u32 = self.const_u32(BVH_INVALID_NODE);
        let c_inf_u32 = self.const_u32(F32_POS_INF_BITS);
        let c_one_u32 = self.const_u32(F32_ONE_BITS);
        let c0_u64 = self.const_u64(0);
        let f0 = self.const_f32(0.0);
        let f_inf = self.const_f32(f32::INFINITY);

        let box_miss = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[
                self.ty_v4u32,
                box_miss,
                c_inv_u32,
                c_inv_u32,
                c_inv_u32,
                c_inv_u32,
            ],
        ));
        let tri_miss = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[
                self.ty_v4u32,
                tri_miss,
                c_inf_u32,
                c_one_u32,
                c0_u32,
                c0_u32,
            ],
        ));

        // Guard: invalid node_ptr, instance/invalid type (>= 6), null address, or unmapped page.
        // Translate `p_node_addr` ONCE and reuse `host_base` for both the unmapped guard and all
        // node loads (all BVH nodes are 64-byte aligned, so 64B Tri/Box16 nodes never straddle a
        // 64 KiB page and 128B Box32 nodes only need a second lookup when `(va & 0xFFFF) > 0xFF80`).
        let is_tri = self.op2(OP_U_LESS_THAN, self.ty_bool, p_node_type, c4_u32);
        let bad_flag = self.op2(OP_I_NOT_EQUAL, self.ty_bool, p_is_invalid, c0_u32);
        let bad_type = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, p_node_type, c6_u32);
        let bad_addr = self.op2(OP_I_EQUAL, self.ty_bool, p_node_addr, c0_u64);
        let mut bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad_flag, bad_type);
        bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad, bad_addr);
        let (host_base_pre, in_page_off, node_avail, sparse_lo32) = if self.sparse_va {
            // Hardware sparse VA: each 2 GiB Sparse VA Chunk is contiguous across 64 KiB pages,
            // and unbound pages strictly return 0 via `residencyNonResidentStrict`. Reject
            // out-of-space (>= 64 GiB), low guard (< 16 MiB), and poison window addresses using
            // 32-bit SALU math so invalid BVH node pointers short-circuit cleanly before any
            // Chunk Table load (`translate_sparse_va` runs inside `lbl_valid`).
            let lo32 = self.u64_lo(p_node_addr);
            let hi32 = self.u64_hi(p_node_addr);
            let c16_u32 = self.const_u32(16);
            let oob = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, hi32, c16_u32);
            let hi_zero = self.op2(OP_I_EQUAL, self.ty_bool, hi32, c0_u32);
            let c_low_guard = self.const_u32(super::mem::STORE_GUARD_PAGES << 16);
            let in_low_guard = self.op2(OP_U_LESS_THAN, self.ty_bool, lo32, c_low_guard);
            let c_poison = self.const_u32(super::mem::STORE_HIGH_GUARD_FIRST << 16);
            let in_poison = self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, lo32, c_poison);
            let bad_low_or_poison = self.op2(OP_LOGICAL_OR, self.ty_bool, in_low_guard, in_poison);
            let bad_low = self.op2(OP_LOGICAL_AND, self.ty_bool, hi_zero, bad_low_or_poison);
            let bad_va = self.op2(OP_LOGICAL_OR, self.ty_bool, oob, bad_low);
            bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad, bad_va);
            (0, c0_u64, c0_u32, lo32)
        } else if self.opts.use_page_table {
            if self.fast_codegen {
                let (node_page, avail_bytes, off32) = self.page_entry_with_run(p_node_addr);
                let unmapped = self.op2(OP_I_EQUAL, self.ty_bool, node_page, p_zero_page);
                bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad, unmapped);
                let off = self.zext64(off32);
                let hb = self.op2(OP_I_ADD, self.ty_u64, node_page, off);
                (hb, off, avail_bytes, 0)
            } else {
                let node_page = self.page_base(p_node_addr);
                let unmapped = self.op2(OP_I_EQUAL, self.ty_bool, node_page, p_zero_page);
                bad = self.op2(OP_LOGICAL_OR, self.ty_bool, bad, unmapped);
                let mask = self.const_u64(0xFFFF);
                let off = self.op2(OP_BITWISE_AND, self.ty_u64, p_node_addr, mask);
                let hb = self.op2(OP_I_ADD, self.ty_u64, node_page, off);
                (hb, off, c0_u32, 0)
            }
        } else {
            (p_node_addr, c0_u64, c0_u32, 0)
        };

        let lbl_bad = self.id();
        let lbl_valid = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_valid, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[bad, lbl_bad, lbl_valid]));

        self.body.push(inst(OP_LABEL, &[lbl_bad]));
        let miss_ret = self.select(self.ty_v4u32, is_tri, tri_miss, box_miss);
        self.body.push(inst(OP_RETURN_VALUE, &[miss_ret]));

        // Valid mapped node: translate sparse VA on demand, then branch Triangle (0..=3) vs Box (4..=5).
        self.body.push(inst(OP_LABEL, &[lbl_valid]));
        let host_base = if self.sparse_va {
            self.translate_sparse_va(p_node_addr)
        } else {
            host_base_pre
        };
        let lbl_tri = self.id();
        let lbl_box = self.id();
        self.body.push(inst(OP_SELECTION_MERGE, &[lbl_box, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[is_tri, lbl_tri, lbl_box]));

        // --- Triangle node (types 0..=3, 64 bytes) ---
        self.body.push(inst(OP_LABEL, &[lbl_tri]));
        let tri_res = self.emit_bvh_triangle_body(
            host_base,
            p_node_type,
            p_ray_origin,
            p_ray_dir,
            f0,
            tri_miss,
        );
        self.body.push(inst(OP_RETURN_VALUE, &[tri_res]));

        // --- Box16 (type 4, 64B) / Box32 (type 5, 128B) ---
        self.body.push(inst(OP_LABEL, &[lbl_box]));
        let is_box16 = self.op2(OP_I_EQUAL, self.ty_bool, p_node_type, c4_u32);
        let lbl_box16 = self.id();
        let lbl_box32 = self.id();
        let lbl_box_merge = self.id();
        self.body
            .push(inst(OP_SELECTION_MERGE, &[lbl_box_merge, 0]));
        self.body
            .push(inst(OP_BRANCH_CONDITIONAL, &[is_box16, lbl_box16, lbl_box32]));

        // Box16 load + unpack (64B, guaranteed in one page)
        self.body.push(inst(OP_LABEL, &[lbl_box16]));
        let dw16 = self.load_psb_dwords_direct(host_base, 16);
        let c16 = [dw16[0], dw16[1], dw16[2], dw16[3]];
        let mut b16 = [[0u32; 6]; 4];
        for i in 0..4 {
            let p0 = self.unpack_half2x16(dw16[4 + 3 * i]);
            let p1 = self.unpack_half2x16(dw16[4 + 3 * i + 1]);
            let p2 = self.unpack_half2x16(dw16[4 + 3 * i + 2]);
            b16[i] = [
                self.extract_f32(p0, 0), // min_x
                self.extract_f32(p0, 1), // min_y
                self.extract_f32(p1, 0), // min_z
                self.extract_f32(p1, 1), // max_x
                self.extract_f32(p2, 0), // max_y
                self.extract_f32(p2, 1), // max_z
            ];
        }
        let pred_box16 = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_box_merge]));

        // Box32 load (16 + 12 = 28 dwords = 112 bytes; last 16B are flags/padding).
        // Low 64B always lie in `node_page`; under `fast_codegen` `CONTIG_RUN` proves the high
        // 48B contiguous whenever `node_avail >= 128` (even across 64 KiB page boundaries).
        self.body.push(inst(OP_LABEL, &[lbl_box32]));
        let dw32_lo = self.load_psb_dwords_direct(host_base, 16);
        let c64_u64 = self.const_u64(64);
        let hi_base = if self.opts.use_page_table && !self.sparse_va {
            let same_page = if self.fast_codegen {
                let c128 = self.const_u32(128);
                self.op2(OP_U_GREATER_THAN_EQUAL, self.ty_bool, node_avail, c128)
            } else {
                let c_ff80 = self.const_u64(0xFF80);
                self.op2(OP_U_LESS_THAN_EQUAL, self.ty_bool, in_page_off, c_ff80)
            };
            let (lbl_same, lbl_next, lbl_hi_merge) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_hi_merge, 0]));
            self.body.push(inst(OP_BRANCH_CONDITIONAL, &[same_page, lbl_same, lbl_next]));

            self.body.push(inst(OP_LABEL, &[lbl_same]));
            let hb_same = self.op2(OP_I_ADD, self.ty_u64, host_base, c64_u64);
            self.body.push(inst(OP_BRANCH, &[lbl_hi_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_next]));
            let addr_hi = self.op2(OP_I_ADD, self.ty_u64, p_node_addr, c64_u64);
            let hi_page = self.page_base(addr_hi);
            let hi_off = if self.fast_codegen {
                let lo32 = self.u64_lo(addr_hi);
                let hi_off32 = self.u32_and_const(lo32, 0xFFFF);
                self.zext64(hi_off32)
            } else {
                let mask = self.const_u64(0xFFFF);
                self.op2(OP_BITWISE_AND, self.ty_u64, addr_hi, mask)
            };
            let hb_next = self.op2(OP_I_ADD, self.ty_u64, hi_page, hi_off);
            self.body.push(inst(OP_BRANCH, &[lbl_hi_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_hi_merge]));
            let phi = self.id();
            self.body.push(inst(OP_PHI, &[self.ty_u64, phi, hb_same, lbl_same, hb_next, lbl_next]));
            phi
        } else if self.sparse_va {
            // All BVH nodes are 64-byte aligned; a 128-byte `Box32` node only straddles a 2 GiB
            // **Sparse VA Chunk** boundary when `(lo32 & 0x7FFF_FFFF) == 0x7FFF_FFC0`. Branch to
            // translate `p_node_addr + 64` so the high 48-byte load never overruns `chunk_buffer[c]`.
            let in_chunk_off = self.u32_and_const(sparse_lo32, 0x7FFF_FFFF);
            let c_straddle = self.const_u32(0x7FFF_FFC0);
            let same_chunk = self.op2(OP_I_NOT_EQUAL, self.ty_bool, in_chunk_off, c_straddle);
            let (lbl_same, lbl_next, lbl_hi_merge) = (self.id(), self.id(), self.id());
            self.body.push(inst(OP_SELECTION_MERGE, &[lbl_hi_merge, 0]));
            self.body
                .push(inst(OP_BRANCH_CONDITIONAL, &[same_chunk, lbl_same, lbl_next]));

            self.body.push(inst(OP_LABEL, &[lbl_same]));
            let hb_same = self.op2(OP_I_ADD, self.ty_u64, host_base, c64_u64);
            self.body.push(inst(OP_BRANCH, &[lbl_hi_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_next]));
            let addr_hi = self.op2(OP_I_ADD, self.ty_u64, p_node_addr, c64_u64);
            let hb_next = self.translate_sparse_va(addr_hi);
            self.body.push(inst(OP_BRANCH, &[lbl_hi_merge]));

            self.body.push(inst(OP_LABEL, &[lbl_hi_merge]));
            let phi = self.id();
            self.body.push(inst(
                OP_PHI,
                &[self.ty_u64, phi, hb_same, lbl_same, hb_next, lbl_next],
            ));
            phi
        } else {
            self.op2(OP_I_ADD, self.ty_u64, host_base, c64_u64)
        };
        let dw32_hi = self.load_psb_dwords_direct(hi_base, 12);
        let mut dw32 = Vec::with_capacity(28);
        dw32.extend_from_slice(&dw32_lo);
        dw32.extend_from_slice(&dw32_hi);
        let c32 = [dw32[0], dw32[1], dw32[2], dw32[3]];
        let mut b32 = [[0u32; 6]; 4];
        for i in 0..4 {
            for k in 0..6 {
                b32[i][k] = self.bitcast_f32(dw32[4 + 6 * i + k]);
            }
        }
        let pred_box32 = self.current_block_label();
        self.body.push(inst(OP_BRANCH, &[lbl_box_merge]));

        // Merge Box16 and Box32 children + AABBs via OpPhi
        self.body.push(inst(OP_LABEL, &[lbl_box_merge]));
        let mut children = [0u32; 4];
        let mut boxes = [[0u32; 6]; 4];
        for i in 0..4 {
            let cid = self.id();
            self.body.push(inst(
                OP_PHI,
                &[self.ty_u32, cid, c16[i], pred_box16, c32[i], pred_box32],
            ));
            children[i] = cid;
            for k in 0..6 {
                let bid = self.id();
                self.body.push(inst(
                    OP_PHI,
                    &[
                        self.ty_f32,
                        bid,
                        b16[i][k],
                        pred_box16,
                        b32[i][k],
                        pred_box32,
                    ],
                ));
                boxes[i][k] = bid;
            }
        }

        // Slab test each child against [0.0, ray_extent]
        let ox = self.extract_f32(p_ray_origin, 0);
        let oy = self.extract_f32(p_ray_origin, 1);
        let oz = self.extract_f32(p_ray_origin, 2);
        let ix = self.extract_f32(p_ray_inv_dir, 0);
        let iy = self.extract_f32(p_ray_inv_dir, 1);
        let iz = self.extract_f32(p_ray_inv_dir, 2);

        let sort_en = self.op2(OP_I_NOT_EQUAL, self.ty_bool, p_box_sort_en, c0_u32);
        let heur_largest = self.op2(OP_I_EQUAL, self.ty_bool, p_box_heur, c1_u32);
        let heur_mid = self.op2(OP_I_EQUAL, self.ty_bool, p_box_heur, c2_u32);

        let mut out_c = [0u32; 4];
        let mut keys = [0u32; 4];
        for i in 0..4 {
            let [min_x, min_y, min_z, max_x, max_y, max_z] = boxes[i];
            let not_zero = self.op2(OP_I_NOT_EQUAL, self.ty_bool, children[i], c0_u32);
            let not_inv = self.op2(OP_I_NOT_EQUAL, self.ty_bool, children[i], c_inv_u32);
            let valid_c = self.op2(OP_LOGICAL_AND, self.ty_bool, not_zero, not_inv);

            // Ordered min <= max rejects NaN and inverted empty boxes.
            let vx = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, min_x, max_x);
            let vy = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, min_y, max_y);
            let vz = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, min_z, max_z);
            let vxy = self.op2(OP_LOGICAL_AND, self.ty_bool, vx, vy);
            let valid_box = self.op2(OP_LOGICAL_AND, self.ty_bool, vxy, vz);

            let t0x = self.slab_t(min_x, ox, ix);
            let t1x = self.slab_t(max_x, ox, ix);
            let t0y = self.slab_t(min_y, oy, iy);
            let t1y = self.slab_t(max_y, oy, iy);
            let t0z = self.slab_t(min_z, oz, iz);
            let t1z = self.slab_t(max_z, oz, iz);

            let min_tx = self.glsl_nmin(t0x, t1x);
            let max_tx = self.glsl_nmax(t0x, t1x);
            let min_ty = self.glsl_nmin(t0y, t1y);
            let max_ty = self.glsl_nmax(t0y, t1y);
            let min_tz = self.glsl_nmin(t0z, t1z);
            let max_tz = self.glsl_nmax(t0z, t1z);

            let tmin_xy = self.glsl_nmax(min_tx, min_ty);
            let tmin_z0 = self.glsl_nmax(min_tz, f0);
            let tmin = self.glsl_nmax(tmin_xy, tmin_z0);

            let tmax_xy = self.glsl_nmin(max_tx, max_ty);
            let tmax_ze = self.glsl_nmin(max_tz, p_ray_extent);
            let tmax = self.glsl_nmin(tmax_xy, tmax_ze);

            let slab_hit = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, tmin, tmax);
            let ok_cb = self.op2(OP_LOGICAL_AND, self.ty_bool, valid_c, valid_box);
            let hit = self.op2(OP_LOGICAL_AND, self.ty_bool, ok_cb, slab_hit);

            out_c[i] = self.select(self.ty_u32, hit, children[i], c_inv_u32);

            // Sort key: closest (tmin), largest (-(tmax - tmin)), midpoint (tmin + tmax); +Inf on miss.
            let span = self.op2(OP_F_SUB, self.ty_f32, tmax, tmin);
            let neg_span = self.op1(OP_F_NEGATE, self.ty_f32, span);
            let mid = self.op2(OP_F_ADD, self.ty_f32, tmin, tmax);
            let k_lm = self.select(self.ty_f32, heur_mid, mid, tmin);
            let k_hit = self.select(self.ty_f32, heur_largest, neg_span, k_lm);
            keys[i] = self.select(self.ty_f32, hit, k_hit, f_inf);
        }

        // 4-element sorting network: (0,1), (2,3), (0,2), (1,3), (1,2)
        for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let gt = self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, keys[a], keys[b]);
            let a_inv = self.op2(OP_I_EQUAL, self.ty_bool, out_c[a], c_inv_u32);
            let b_val = self.op2(OP_I_NOT_EQUAL, self.ty_bool, out_c[b], c_inv_u32);
            let miss_before_hit = self.op2(OP_LOGICAL_AND, self.ty_bool, a_inv, b_val);
            let want = self.op2(OP_LOGICAL_OR, self.ty_bool, gt, miss_before_hit);
            let swap = self.op2(OP_LOGICAL_AND, self.ty_bool, sort_en, want);

            let na = self.select(self.ty_u32, swap, out_c[b], out_c[a]);
            let nb = self.select(self.ty_u32, swap, out_c[a], out_c[b]);
            let ka = self.select(self.ty_f32, swap, keys[b], keys[a]);
            let kb = self.select(self.ty_f32, swap, keys[a], keys[b]);
            out_c[a] = na;
            out_c[b] = nb;
            keys[a] = ka;
            keys[b] = kb;
        }

        let box_res = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v4u32, box_res, out_c[0], out_c[1], out_c[2], out_c[3]],
        ));
        self.body.push(inst(OP_RETURN_VALUE, &[box_res]));

        // Assemble the complete OpFunction into `self.helper_fns`.
        let mut fn_insts = Vec::with_capacity(self.body.len() + self.func_vars.len() + 14);
        fn_insts.push(inst(OP_FUNCTION, &[self.ty_v4u32, fn_id, 0, ty_fn]));
        for &(ty, pid) in &[
            (self.ty_u64, p_pt_bda),
            (self.ty_u64, p_zero_page),
            (self.ty_u64, p_node_addr),
            (self.ty_u32, p_node_type),
            (self.ty_u32, p_is_invalid),
            (self.ty_u32, p_box_sort_en),
            (self.ty_u32, p_box_heur),
            (self.ty_f32, p_ray_extent),
            (self.ty_v3f32, p_ray_origin),
            (self.ty_v3f32, p_ray_dir),
            (self.ty_v3f32, p_ray_inv_dir),
        ] {
            fn_insts.push(inst(OP_FUNCTION_PARAMETER, &[ty, pid]));
        }
        // Entry label must precede function-scope variables.
        let mut body_iter = self.body.drain(..);
        if let Some(first_lbl) = body_iter.next() {
            fn_insts.push(first_lbl);
        }
        fn_insts.append(&mut self.func_vars);
        fn_insts.extend(body_iter);
        fn_insts.push(inst(OP_FUNCTION_END, &[]));
        self.helper_fns.push(fn_insts);

        // Restore main function builder state.
        self.body = saved_body;
        self.func_vars = saved_func_vars;
        self.val_page_table_bda = saved_pt_bda;
        self.resume_ssa_for_helper(saved_ssa);

        fn_id
    }

    /// Load `n` consecutive dwords directly from an already-translated host BDA using `uvec4`
    /// loads (no page-table lookups).
    fn load_psb_dwords_direct(&mut self, host_base: u32, n: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(n as usize);
        let mut k = 0u32;
        while k < n {
            let addr = if k == 0 {
                host_base
            } else {
                let c = self.const_u64(4 * k as u64);
                self.op2(OP_I_ADD, self.ty_u64, host_base, c)
            };
            if n - k >= 4 {
                let p = self.id();
                self.body
                    .push(inst(OP_CONVERT_U_TO_PTR, &[self.ty_ptr_psb_v4u32, p, addr]));
                let v = self.id();
                let mem_ops = self.guest_psb_load_mem_ops();
                self.body
                    .push(inst(OP_LOAD, &[self.ty_v4u32, v, p, mem_ops, 4]));
                for j in 0..4 {
                    let e = self.id();
                    self.body
                        .push(inst(OP_COMPOSITE_EXTRACT, &[self.ty_u32, e, v, j]));
                    out.push(e);
                }
                k += 4;
            } else {
                out.push(self.load_psb_u32(addr));
                k += 1;
            }
        }
        out
    }

    fn emit_bvh_triangle_body(
        &mut self,
        host_base: u32,
        node_type: u32,
        ray_origin: u32,
        ray_dir: u32,
        f0: u32,
        tri_miss: u32,
    ) -> u32 {
        let dw = self.load_psb_dwords_direct(host_base, 16);
        let mk_v3 = |b: &mut Self, base: usize| -> u32 {
            let x = b.bitcast_f32(dw[base]);
            let y = b.bitcast_f32(dw[base + 1]);
            let z = b.bitcast_f32(dw[base + 2]);
            let v = b.id();
            b.body
                .push(inst(OP_COMPOSITE_CONSTRUCT, &[b.ty_v3f32, v, x, y, z]));
            v
        };
        let v0 = mk_v3(self, 0);
        let v1 = mk_v3(self, 3);
        let v2 = mk_v3(self, 6);
        let v3 = mk_v3(self, 9);
        let v4 = mk_v3(self, 12);

        // RDNA 2 triangle pair / quad vertex mapping by subtype (0..=3):
        //   0: (v0, v1, v2), 1: (v1, v3, v2), 2: (v2, v3, v4), 3: (v2, v4, v0)
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let is1 = self.op2(OP_I_EQUAL, self.ty_bool, node_type, c1);
        let is2 = self.op2(OP_I_EQUAL, self.ty_bool, node_type, c2);
        let is3 = self.op2(OP_I_EQUAL, self.ty_bool, node_type, c3);

        let a01 = self.select_v3f32(is1, v1, v0);
        let a012 = self.select_v3f32(is2, v2, a01);
        let a = self.select_v3f32(is3, v2, a012);

        let b01 = self.select_v3f32(is1, v3, v1);
        let b012 = self.select_v3f32(is2, v3, b01);
        let b = self.select_v3f32(is3, v4, b012);

        let c012 = self.select_v3f32(is2, v4, v2);
        let c = self.select_v3f32(is3, v0, c012);

        // Möller–Trumbore:
        //   e1 = b - a, e2 = c - a, s = origin - a
        //   p = cross(dir, e2), t_den = dot(e1, p)  (>0 front-face)
        //   u_num = dot(s, p), q = cross(s, e1), v_num = dot(dir, q), t_num = dot(e2, q)
        let e1 = self.op2(OP_F_SUB, self.ty_v3f32, b, a);
        let e2 = self.op2(OP_F_SUB, self.ty_v3f32, c, a);
        let s = self.op2(OP_F_SUB, self.ty_v3f32, ray_origin, a);

        let p = self.glsl_cross(ray_dir, e2);
        let t_den = self.op2(OP_DOT, self.ty_f32, e1, p);
        let u_num = self.op2(OP_DOT, self.ty_f32, s, p);
        let q = self.glsl_cross(s, e1);
        let v_num = self.op2(OP_DOT, self.ty_f32, ray_dir, q);
        let t_num = self.op2(OP_DOT, self.ty_f32, e2, q);
        let uv_sum = self.op2(OP_F_ADD, self.ty_f32, u_num, v_num);

        // Front-face hit (t_den > 0): u_num >= 0 && v_num >= 0 && u_num + v_num <= t_den
        let den_pos = self.op2(OP_F_ORD_GREATER_THAN, self.ty_bool, t_den, f0);
        let u_ge0 = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, u_num, f0);
        let v_ge0 = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, v_num, f0);
        let uv_le = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, uv_sum, t_den);
        let p0 = self.op2(OP_LOGICAL_AND, self.ty_bool, den_pos, u_ge0);
        let p1 = self.op2(OP_LOGICAL_AND, self.ty_bool, v_ge0, uv_le);
        let pos_hit = self.op2(OP_LOGICAL_AND, self.ty_bool, p0, p1);

        // Back-face hit (t_den < 0): u_num <= 0 && v_num <= 0 && u_num + v_num >= t_den
        let den_neg = self.op2(OP_F_ORD_LESS_THAN, self.ty_bool, t_den, f0);
        let u_le0 = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, u_num, f0);
        let v_le0 = self.op2(OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, v_num, f0);
        let uv_ge = self.op2(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, uv_sum, t_den);
        let n0 = self.op2(OP_LOGICAL_AND, self.ty_bool, den_neg, u_le0);
        let n1 = self.op2(OP_LOGICAL_AND, self.ty_bool, v_le0, uv_ge);
        let neg_hit = self.op2(OP_LOGICAL_AND, self.ty_bool, n0, n1);

        let bary_hit = self.op2(OP_LOGICAL_OR, self.ty_bool, pos_hit, neg_hit);
        let t_ok = self.op2(OP_F_ORD_EQUAL, self.ty_bool, t_num, t_num);
        let hit = self.op2(OP_LOGICAL_AND, self.ty_bool, bary_hit, t_ok);

        let r0 = self.bitcast_u32(t_num);
        let r1 = self.bitcast_u32(t_den);
        let r2 = self.bitcast_u32(u_num);
        let r3 = self.bitcast_u32(v_num);
        let hit_vec = self.id();
        self.body.push(inst(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v4u32, hit_vec, r0, r1, r2, r3],
        ));
        self.select(self.ty_v4u32, hit, hit_vec, tri_miss)
    }

    fn select_v3f32(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let out = self.id();
        self.body
            .push(inst(OP_SELECT, &[self.ty_v3f32, out, cond, a, b]));
        out
    }

    fn glsl_cross(&mut self, a: u32, b: u32) -> u32 {
        let out = self.id();
        self.body.push(inst(
            OP_EXT_INST,
            &[self.ty_v3f32, out, self.glsl_ext, GLSL_CROSS, a, b],
        ));
        out
    }

    fn slab_t(&mut self, bound: u32, orig: u32, inv_dir: u32) -> u32 {
        let diff = self.op2(OP_F_SUB, self.ty_f32, bound, orig);
        self.op2(OP_F_MUL, self.ty_f32, diff, inv_dir)
    }

    fn glsl_nmin(&mut self, a: u32, b: u32) -> u32 {
        let out = self.id();
        self.body.push(inst(
            OP_EXT_INST,
            &[self.ty_f32, out, self.glsl_ext, GLSL_NMIN, a, b],
        ));
        out
    }

    fn glsl_nmax(&mut self, a: u32, b: u32) -> u32 {
        let out = self.id();
        self.body.push(inst(
            OP_EXT_INST,
            &[self.ty_f32, out, self.glsl_ext, GLSL_NMAX, a, b],
        ));
        out
    }
}
