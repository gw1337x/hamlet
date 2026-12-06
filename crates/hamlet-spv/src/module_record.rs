//! Test-only SPIR-V module recorder (M7-V3 review: rollback parity over the whole suite).
//!
//! When [`RECORD_VAR`] names a file, every module that [`crate::emit::try_emit_module_narrowed`]
//! emits appends one line to it. The line holds a key, the M7-V3 lowering flags in effect, and
//! the module's word count and hash:
//! `<key:016x> <flags> <words> <hash:016x>`.
//! - The key is `fnv1a64` over the IR's `Debug` text, the options' `Debug` text and the pre-M7-V3
//!   codegen variant bits (0..=5). So the same program compiled the same way gets the same key
//!   in M7-V2 and M7-V3 code.
//! - `flags` packs: bit 0 = Direct Mesh Export on (variant bit 6), bit 1 = Wave32 Narrowing on
//!   (variant bit 7), bit 2 = this emission was narrowed.
//!
//! `rollback_suite_tests` replays the whole `hamlet-spv` suite with the recorder on and both
//! M7-V3 flags at `0`. Each `flags == 0` record is compared against the manifest recorded from the
//! M7-V2 suite (`testdata/m7v2_suite_modules.txt`). The same recorder, run before and after a
//! refactor, shows that the refactor is bit-identical over every module.

use hamlet_ir::{CompileOptions, IrModule};
use std::io::Write;
use std::sync::Mutex;

/// Environment variable naming the record file (append mode).
pub(crate) const RECORD_VAR: &str = "HAMLET_SPV_MODULE_RECORD";

/// Codegen variant bits that existed before M7-V3 (legacy CFG / BDA, HW-RT lift, fast, diag,
/// sparse VA).
pub(crate) const PRE_M7V3_VARIANT_BITS: u64 = 0x3F;

pub(crate) fn fnv1a64_bytes(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Record one emitted module when [`RECORD_VAR`] is set.
pub(crate) fn record(ir: &IrModule, opts: &CompileOptions, narrowed: bool, spirv: &[u32]) {
    static FILE: Mutex<()> = Mutex::new(());
    let Some(path) = std::env::var_os(RECORD_VAR) else {
        return;
    };
    let variant = crate::codegen_variant_for_sparse_va(opts.sparse_va.unwrap_or_else(crate::sparse_va_enabled));
    let mut key = fnv1a64_bytes(FNV_OFFSET, format!("{ir:?}").as_bytes());
    key = fnv1a64_bytes(key, format!("{opts:?}").as_bytes());
    key = fnv1a64_bytes(key, &(variant & PRE_M7V3_VARIANT_BITS).to_le_bytes());
    let flags = ((variant >> 6) & 3) | (u64::from(narrowed) << 2);
    let hash = spirv.iter().fold(FNV_OFFSET, |h, w| fnv1a64_bytes(h, &w.to_le_bytes()));
    let line = format!("{key:016x} {flags} {} {hash:016x}\n", spirv.len());
    let _lock = FILE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open module record");
    f.write_all(line.as_bytes()).expect("write module record");
}
