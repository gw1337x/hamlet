//! Hand-assembled SPIR-V 1.6 modules for the built-in presentation pipeline.
//!
//! The draw-visualisation pipeline needs exactly two tiny shaders, so they are assembled
//! here word by word rather than pulling in a shader compiler:
//!
//! * [`hud_vertex_shader`] — expands `gl_VertexIndex` 0..5 into a quad spanning the
//!   push-constant rectangle `rect = (x0, y0, x1, y1)` in NDC and forwards `color`.
//! * [`hud_fragment_shader`] — writes the interpolated colour to location 0.
//!
//! Push-constant block (both stages): `{ vec4 rect; vec4 color; }` (32 bytes).

/// Size in bytes of the built-in pipeline's push-constant block.
pub const HUD_PUSH_CONSTANT_BYTES: u32 = 32;

mod op {
    pub const CAPABILITY: u16 = 17;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const F_ADD: u16 = 129;
    pub const F_SUB: u16 = 131;
    pub const F_MUL: u16 = 133;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const BITWISE_AND: u16 = 199;
    pub const LABEL: u16 = 248;
    pub const RETURN: u16 = 253;
}

const CAP_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const MODEL_VERTEX: u32 = 0;
const MODEL_FRAGMENT: u32 = 4;
const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;

/// Minimal SPIR-V module builder: sections are kept apart so instructions can be emitted
/// in any order and still serialise in the mandated logical layout.
#[derive(Default)]
pub(crate) struct Module {
    bound: u32,
    preamble: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
}

pub(crate) fn inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode as u32);
    out.extend_from_slice(operands);
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Module {
    pub(crate) fn new() -> Self {
        Self { bound: 1, ..Default::default() }
    }
    pub(crate) fn id(&mut self) -> u32 {
        let i = self.bound;
        self.bound += 1;
        i
    }
    pub(crate) fn pre(&mut self, opcode: u16, ops: &[u32]) {
        inst(&mut self.preamble, opcode, ops);
    }
    pub(crate) fn ann(&mut self, opcode: u16, ops: &[u32]) {
        inst(&mut self.annotations, opcode, ops);
    }
    /// Emit a type, constant or global-variable instruction.
    pub(crate) fn global(&mut self, opcode: u16, ops: &[u32]) {
        inst(&mut self.globals, opcode, ops);
    }
    pub(crate) fn code(&mut self, opcode: u16, ops: &[u32]) {
        inst(&mut self.code, opcode, ops);
    }
    pub(crate) fn entry_point(&mut self, model: u32, func: u32, interface: &[u32]) {
        let mut ops = vec![model, func];
        ops.extend(string_words("main"));
        ops.extend_from_slice(interface);
        self.pre(op::ENTRY_POINT, &ops);
    }
    pub(crate) fn finish(self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, self.bound, 0];
        w.extend(self.preamble);
        w.extend(self.annotations);
        w.extend(self.globals);
        w.extend(self.code);
        w
    }
}

/// Built-in HUD vertex shader (SPIR-V 1.6).
pub fn hud_vertex_shader() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    let t_void = m.id();
    let t_fn = m.id();
    let t_f32 = m.id();
    let t_i32 = m.id();
    let t_v2 = m.id();
    let t_v4 = m.id();
    let t_pc = m.id();
    let p_pc = m.id();
    let v_pc = m.id();
    let p_pc_v4 = m.id();
    let p_in_i32 = m.id();
    let v_vid = m.id();
    let p_out_v4 = m.id();
    let v_pos = m.id();
    let v_col = m.id();
    let c0 = m.id();
    let c1 = m.id();
    let c26 = m.id();
    let c52 = m.id();
    let f0 = m.id();
    let f1 = m.id();

    m.pre(op::CAPABILITY, &[CAP_SHADER]);
    m.pre(op::MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    m.entry_point(MODEL_VERTEX, main, &[v_pc, v_vid, v_pos, v_col]);

    m.ann(op::DECORATE, &[t_pc, DEC_BLOCK]);
    m.ann(op::MEMBER_DECORATE, &[t_pc, 0, DEC_OFFSET, 0]);
    m.ann(op::MEMBER_DECORATE, &[t_pc, 1, DEC_OFFSET, 16]);
    m.ann(op::DECORATE, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    m.ann(op::DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    m.ann(op::DECORATE, &[v_col, DEC_LOCATION, 0]);

    m.global(op::TYPE_VOID, &[t_void]);
    m.global(op::TYPE_FUNCTION, &[t_fn, t_void]);
    m.global(op::TYPE_FLOAT, &[t_f32, 32]);
    m.global(op::TYPE_INT, &[t_i32, 32, 1]);
    m.global(op::TYPE_VECTOR, &[t_v2, t_f32, 2]);
    m.global(op::TYPE_VECTOR, &[t_v4, t_f32, 4]);
    m.global(op::TYPE_STRUCT, &[t_pc, t_v4, t_v4]);
    m.global(op::TYPE_POINTER, &[p_pc, SC_PUSH_CONSTANT, t_pc]);
    m.global(op::VARIABLE, &[p_pc, v_pc, SC_PUSH_CONSTANT]);
    m.global(op::TYPE_POINTER, &[p_pc_v4, SC_PUSH_CONSTANT, t_v4]);
    m.global(op::TYPE_POINTER, &[p_in_i32, SC_INPUT, t_i32]);
    m.global(op::VARIABLE, &[p_in_i32, v_vid, SC_INPUT]);
    m.global(op::TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    m.global(op::VARIABLE, &[p_out_v4, v_pos, SC_OUTPUT]);
    m.global(op::VARIABLE, &[p_out_v4, v_col, SC_OUTPUT]);
    m.global(op::CONSTANT, &[t_i32, c0, 0]);
    m.global(op::CONSTANT, &[t_i32, c1, 1]);
    // Corner masks over vertex 0..5 = (0,0) (1,0) (0,1) (1,0) (1,1) (0,1).
    m.global(op::CONSTANT, &[t_i32, c26, 0b011010]);
    m.global(op::CONSTANT, &[t_i32, c52, 0b110100]);
    m.global(op::CONSTANT, &[t_f32, f0, 0.0f32.to_bits()]);
    m.global(op::CONSTANT, &[t_f32, f1, 1.0f32.to_bits()]);

    let label = m.id();
    m.code(op::FUNCTION, &[t_void, main, 0, t_fn]);
    m.code(op::LABEL, &[label]);
    let vi = m.id();
    m.code(op::LOAD, &[t_i32, vi, v_vid]);
    let corner = |m: &mut Module, mask: u32| {
        let sh = m.id();
        m.code(op::SHIFT_RIGHT_ARITHMETIC, &[t_i32, sh, mask, vi]);
        let bit = m.id();
        m.code(op::BITWISE_AND, &[t_i32, bit, sh, c1]);
        let f = m.id();
        m.code(op::CONVERT_S_TO_F, &[t_f32, f, bit]);
        f
    };
    let fx = corner(&mut m, c26);
    let fy = corner(&mut m, c52);
    let t = m.id();
    m.code(op::COMPOSITE_CONSTRUCT, &[t_v2, t, fx, fy]);
    let rect_ptr = m.id();
    m.code(op::ACCESS_CHAIN, &[p_pc_v4, rect_ptr, v_pc, c0]);
    let rect = m.id();
    m.code(op::LOAD, &[t_v4, rect, rect_ptr]);
    let lo = m.id();
    m.code(op::VECTOR_SHUFFLE, &[t_v2, lo, rect, rect, 0, 1]);
    let hi = m.id();
    m.code(op::VECTOR_SHUFFLE, &[t_v2, hi, rect, rect, 2, 3]);
    let span = m.id();
    m.code(op::F_SUB, &[t_v2, span, hi, lo]);
    let scaled = m.id();
    m.code(op::F_MUL, &[t_v2, scaled, span, t]);
    let p = m.id();
    m.code(op::F_ADD, &[t_v2, p, lo, scaled]);
    let px = m.id();
    m.code(op::COMPOSITE_EXTRACT, &[t_f32, px, p, 0]);
    let py = m.id();
    m.code(op::COMPOSITE_EXTRACT, &[t_f32, py, p, 1]);
    let pos = m.id();
    m.code(op::COMPOSITE_CONSTRUCT, &[t_v4, pos, px, py, f0, f1]);
    m.code(op::STORE, &[v_pos, pos]);
    let col_ptr = m.id();
    m.code(op::ACCESS_CHAIN, &[p_pc_v4, col_ptr, v_pc, c1]);
    let col = m.id();
    m.code(op::LOAD, &[t_v4, col, col_ptr]);
    m.code(op::STORE, &[v_col, col]);
    m.code(op::RETURN, &[]);
    m.code(op::FUNCTION_END, &[]);
    m.finish()
}

/// Built-in HUD fragment shader (SPIR-V 1.6).
pub fn hud_fragment_shader() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    let t_void = m.id();
    let t_fn = m.id();
    let t_f32 = m.id();
    let t_v4 = m.id();
    let p_in = m.id();
    let p_out = m.id();
    let v_in = m.id();
    let v_out = m.id();

    m.pre(op::CAPABILITY, &[CAP_SHADER]);
    m.pre(op::MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    m.entry_point(MODEL_FRAGMENT, main, &[v_in, v_out]);
    m.pre(op::EXECUTION_MODE, &[main, MODE_ORIGIN_UPPER_LEFT]);

    m.ann(op::DECORATE, &[v_in, DEC_LOCATION, 0]);
    m.ann(op::DECORATE, &[v_out, DEC_LOCATION, 0]);

    m.global(op::TYPE_VOID, &[t_void]);
    m.global(op::TYPE_FUNCTION, &[t_fn, t_void]);
    m.global(op::TYPE_FLOAT, &[t_f32, 32]);
    m.global(op::TYPE_VECTOR, &[t_v4, t_f32, 4]);
    m.global(op::TYPE_POINTER, &[p_in, SC_INPUT, t_v4]);
    m.global(op::TYPE_POINTER, &[p_out, SC_OUTPUT, t_v4]);
    m.global(op::VARIABLE, &[p_in, v_in, SC_INPUT]);
    m.global(op::VARIABLE, &[p_out, v_out, SC_OUTPUT]);

    let label = m.id();
    m.code(op::FUNCTION, &[t_void, main, 0, t_fn]);
    m.code(op::LABEL, &[label]);
    let c = m.id();
    m.code(op::LOAD, &[t_v4, c, v_in]);
    m.code(op::STORE, &[v_out, c]);
    m.code(op::RETURN, &[]);
    m.code(op::FUNCTION_END, &[]);
    m.finish()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Run the Vulkan SDK's `spirv-val` (if installed) over a module.
    pub(crate) fn spirv_val(name: &str, words: &[u32]) {
        let Some(sdk) = std::env::var_os("VULKAN_SDK") else {
            eprintln!("VULKAN_SDK not set; skipping spirv-val for {name}");
            return;
        };
        let exe = std::path::Path::new(&sdk).join("Bin").join("spirv-val.exe");
        if !exe.exists() {
            eprintln!("spirv-val not found; skipping {name}");
            return;
        }
        let path = std::env::temp_dir().join(format!("hamlet-vk-{name}-{}.spv", std::process::id()));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let out = std::process::Command::new(exe)
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val rejected {name}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn hud_shaders_are_valid_spirv_1_6() {
        let vs = hud_vertex_shader();
        let fs = hud_fragment_shader();
        for w in [&vs, &fs] {
            assert_eq!(w[0], 0x0723_0203);
            assert_eq!(w[1], 0x0001_0600);
        }
        spirv_val("hud-vs", &vs);
        spirv_val("hud-fs", &fs);
    }
}
