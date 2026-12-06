// Exact Khronos SPIR-V 1.6 specification constants (zero external dependencies).

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
pub const HAMLET_GENERATOR_ID: u32 = 0x484D_0001;

// Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_INT64: u32 = 11;
pub const CAP_INT64_ATOMICS: u32 = 12;
pub const CAP_INT16: u32 = 22;
pub const CAP_INT8: u32 = 39;
pub const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
pub const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
pub const CAP_INT64_IMAGE_EXT: u32 = 5016;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub const CAP_DENORM_PRESERVE: u32 = 4464;
pub const CAP_DENORM_FLUSH_TO_ZERO: u32 = 4465;
pub const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
pub const CAP_RAY_QUERY_KHR: u32 = 4472;
pub const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
pub const CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
pub const CAP_FLOAT_CONTROLS_2: u32 = 6029;

// Addressing & Memory Models
pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub const MEM_VULKAN: u32 = 3;

// Execution Models & Modes
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
pub const EXEC_MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
pub const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
pub const EXEC_MODE_FP_FAST_MATH_DEFAULT: u32 = 6028;

// Storage Classes
pub const SC_UNIFORM_CONSTANT: u32 = 0;
pub const SC_INPUT: u32 = 1;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_FUNCTION: u32 = 7;
pub const SC_PUSH_CONSTANT: u32 = 9;
pub const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const DEC_FP_FAST_MATH_MODE: u32 = 40;

// Builtins
pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub const BUILTIN_SUBGROUP_SIZE: u32 = 36;
pub const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BUILTIN_SUBGROUP_ID: u32 = 40;

// Scopes & Memory Semantics
pub const SCOPE_DEVICE: u32 = 1;
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;
pub const SEM_NONE: u32 = 0x0000;
pub const SEM_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x0108; // AcquireRelease(0x8) | WorkgroupMemory(0x100)
pub const SEM_ACQUIRE_RELEASE_BARRIER: u32 = 0x0948; // AcquireRelease(0x8) | UniformMemory(0x40) | WorkgroupMemory(0x100) | ImageMemory(0x800)
pub const SEM_ACQUIRE_DEVICE_MEM: u32 = 0x0842; // Acquire(0x2) | UniformMemory(0x40) | ImageMemory(0x800)
pub const SEM_ACQUIRE_RELEASE_UNIFORM: u32 = 0x0048; // AcquireRelease(0x8) | UniformMemory(0x40)
pub const SEM_ACQUIRE_UNIFORM: u32 = 0x0042; // Acquire(0x2) | UniformMemory(0x40)
pub const SEM_ACQUIRE_RELEASE_IMAGE: u32 = 0x0808; // AcquireRelease(0x8) | ImageMemory(0x800)
pub const SEM_ACQUIRE_IMAGE: u32 = 0x0802; // Acquire(0x2) | ImageMemory(0x800)

// Memory Operands
pub const MEM_OP_ALIGNED: u32 = 0x02;
pub const MEM_OP_NON_PRIVATE_POINTER: u32 = 0x20;

// Opcodes
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_EXECUTION_MODE_ID: u16 = 331;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_PARAMETER: u16 = 55;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_FUNCTION_CALL: u16 = 57;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_U_CONVERT: u16 = 113;
pub const OP_S_CONVERT: u16 = 114;
pub const OP_CONVERT_U_TO_PTR: u16 = 120;
pub const OP_BITCAST: u16 = 124;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_F_DIV: u16 = 136;
pub const OP_DOT: u16 = 148;
pub const OP_IS_NAN: u16 = 156;
pub const OP_IS_INF: u16 = 157;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_LOGICAL_NOT: u16 = 168;
pub const OP_SELECT: u16 = 169;
pub const OP_PHI: u16 = 245;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_NOT: u16 = 200;
pub const OP_BIT_REVERSE: u16 = 204;
pub const OP_BIT_COUNT: u16 = 205;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_MEMORY_BARRIER: u16 = 225;
pub const OP_ATOMIC_I_ADD: u16 = 234;
pub const OP_ATOMIC_AND: u16 = 240;
pub const OP_ATOMIC_OR: u16 = 241;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_SWITCH: u16 = 251;
pub const OP_RETURN: u16 = 253;
pub const OP_RETURN_VALUE: u16 = 254;
pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;

// SPV_KHR_ray_query opcodes
pub const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
pub const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
pub const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
pub const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
pub const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
pub const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
pub const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
pub const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR: u16 = 6020;
pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR: u16 = 6021;
pub const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
pub const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
pub const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
pub const OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;

// GLSL.std.450 opcodes
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_TRUNC: u32 = 3;
pub const GLSL_FABS: u32 = 4;
pub const GLSL_SABS: u32 = 5;
pub const GLSL_FLOOR: u32 = 8;
pub const GLSL_CEIL: u32 = 9;
pub const GLSL_FRACT: u32 = 10;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_EXP2: u32 = 29;
pub const GLSL_LOG2: u32 = 30;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_INVERSE_SQRT: u32 = 32;
pub const GLSL_UMIN: u32 = 38;
pub const GLSL_SMIN: u32 = 39;
pub const GLSL_UMAX: u32 = 41;
pub const GLSL_SMAX: u32 = 42;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_PACK_HALF_2X16: u32 = 58;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub const GLSL_CROSS: u32 = 68;
pub const GLSL_FIND_ILSB: u32 = 73;
pub const GLSL_FIND_UMSB: u32 = 75;
pub const GLSL_NMIN: u32 = 79;
pub const GLSL_NMAX: u32 = 80;
pub const GLSL_NCLAMP: u32 = 81;

pub fn encode_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1; // NUL terminator
    let word_count = total_bytes.div_ceil(4);
    let mut words = vec![0u32; word_count];
    for (idx, &b) in bytes.iter().enumerate() {
        words[idx / 4] |= (b as u32) << ((idx % 4) * 8);
    }
    words
}

// ---------------------------------------------------------------------------------------------
// Milestone 4: graphics stages, descriptor-indexed images, extra compare / conversion opcodes
// ---------------------------------------------------------------------------------------------

pub const CAP_SAMPLED_CUBE_ARRAY: u32 = 22;
pub const CAP_STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
pub const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
pub const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
pub const CAP_SAMPLED_1D: u32 = 43;
pub const CAP_IMAGE_1D: u32 = 44;
pub const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub const EXEC_MODE_DEPTH_REPLACING: u32 = 12;

pub const SC_OUTPUT: u32 = 3;

pub const DEC_FLAT: u32 = 14;
pub const DEC_LOCATION: u32 = 30;

pub const BUILTIN_POSITION: u32 = 0;
pub const BUILTIN_FRAG_COORD: u32 = 15;
pub const BUILTIN_FRONT_FACING: u32 = 17;
pub const BUILTIN_SAMPLE_MASK: u32 = 20;
pub const BUILTIN_FRAG_DEPTH: u32 = 22;
pub const BUILTIN_VERTEX_INDEX: u32 = 42;
pub const BUILTIN_INSTANCE_INDEX: u32 = 43;
/// `firstInstance` of the draw (`DrawParameters`, core in SPIR-V 1.3).
pub const BUILTIN_BASE_INSTANCE: u32 = 4425;
pub const CAP_DRAW_PARAMETERS: u32 = 4427;

// Image dimensionality (OpTypeImage `Dim`)
pub const DIM_1D: u32 = 0;
pub const DIM_2D: u32 = 1;
pub const DIM_3D: u32 = 2;
pub const DIM_CUBE: u32 = 3;

// Image operand bits
pub const IMG_OP_BIAS: u32 = 0x1;
pub const IMG_OP_LOD: u32 = 0x2;
pub const IMG_OP_GRAD: u32 = 0x4;
pub const IMG_OP_SAMPLE: u32 = 0x40;

pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLER: u16 = 26;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_COPY_OBJECT: u16 = 83;
pub const OP_SAMPLED_IMAGE: u16 = 86;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_GATHER: u16 = 96;
pub const OP_IMAGE_DREF_GATHER: u16 = 97;
pub const OP_IMAGE_WRITE: u16 = 99;
pub const OP_F_UNORD_EQUAL: u16 = 181;
pub const OP_F_UNORD_LESS_THAN: u16 = 185;
pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub const OP_TERMINATE_INVOCATION: u16 = 4416;

pub const GLSL_LDEXP: u32 = 53;

pub const CAP_DERIVATIVE_CONTROL: u32 = 51;
pub const OP_DPDX_FINE: u16 = 210;
pub const OP_DPDY_FINE: u16 = 211;

// Milestone 6 phase 2B (SPIR-V 1.6 unified spec / GLSL.std.450 numbers).
pub const OP_COMPOSITE_INSERT: u16 = 82;
pub const OP_F_CONVERT: u16 = 115;
pub const OP_BIT_FIELD_INSERT: u16 = 201;
pub const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
pub const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
pub const OP_ATOMIC_EXCHANGE: u16 = 229;
pub const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub const OP_ATOMIC_I_SUB: u16 = 235;
pub const OP_ATOMIC_S_MIN: u16 = 236;
pub const OP_ATOMIC_U_MIN: u16 = 237;
pub const OP_ATOMIC_S_MAX: u16 = 238;
pub const OP_ATOMIC_U_MAX: u16 = 239;
pub const OP_ATOMIC_XOR: u16 = 242;
pub const OP_IMAGE_READ: u16 = 98;
pub const OP_IMAGE_TEXEL_POINTER: u16 = 60;
pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
pub const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub const FUNC_CTRL_DONT_INLINE: u32 = 2;
pub const CAP_IMAGE_QUERY: u32 = 50;
pub const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
pub const IMG_OP_CONST_OFFSET: u32 = 0x8;
pub const IMG_OP_OFFSET: u32 = 0x10;
pub const IMG_OP_MIN_LOD: u32 = 0x80;
pub const CAP_MIN_LOD: u32 = 42;
pub const GLSL_FMIN: u32 = 37;
pub const GLSL_FMAX: u32 = 40;
pub const GLSL_FCLAMP: u32 = 43;
pub const GLSL_UCLAMP: u32 = 44;
pub const GLSL_SCLAMP: u32 = 45;
pub const GLSL_FREXP: u32 = 52;
pub const GLSL_FIND_SMSB: u32 = 74;
pub const GLSL_FSIGN: u32 = 6;
pub const OP_IMAGE_QUERY_LOD: u16 = 105;
pub const SC_IMAGE: u32 = 11;
pub const IMAGE_FORMAT_R32UI: u32 = 33;
pub const IMAGE_FORMAT_R64UI: u32 = 40;

// --- Mesh stage (SPV_EXT_mesh_shader, m6 p3a3) ---
pub const CAP_MESH_SHADING_EXT: u32 = 5283;
pub const CAP_CLIP_DISTANCE: u32 = 32;
pub const CAP_MULTI_VIEWPORT: u32 = 57;
pub const CAP_SHADER_LAYER: u32 = 69;
pub const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
pub const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
pub const BUILTIN_CLIP_DISTANCE: u32 = 3;
pub const BUILTIN_LAYER: u32 = 9;
pub const BUILTIN_VIEWPORT_INDEX: u32 = 10;
pub const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
pub const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
pub const EXEC_MODEL_MESH_EXT: u32 = 5365;
pub const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
pub const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
pub const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
pub const OP_ATOMIC_LOAD: u16 = 227;
pub const OP_ATOMIC_STORE: u16 = 228;
pub const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
pub const OP_U_MOD: u16 = 137;
// m6 p3b (prep K): fragment quad operations and the single-lane replica model.
pub const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
pub const CAP_QUAD_CONTROL_KHR: u32 = 5087;
pub const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
pub const OP_GROUP_NON_UNIFORM_QUAD_ANY_KHR: u16 = 5111;
pub const EXEC_MODE_QUAD_DERIVATIVES_KHR: u32 = 5088;
pub const EXEC_MODE_REQUIRE_FULL_QUADS_KHR: u32 = 5089;
pub const EXEC_MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
pub const BUILTIN_HELPER_INVOCATION: u32 = 23;
pub const MEM_ACCESS_VOLATILE: u32 = 0x1;
