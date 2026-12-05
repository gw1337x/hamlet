//! Census of fixed-function state the title asks for through D3D12 descs and command-list calls
//! (m6 p3m12; systematic audit section 5.3 items 3 and 6, open measurements M1 / M2).
//!
//! Each distinct value is counted under a short text key and written to the D3D12 report as
//! `hw_state_census`, so one run answers "which depth-bias / depth-bounds values does the title
//! use" without a log scan. With `HAMLET_3D_LOG=1` the first uses of each kind are also printed.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// Distinct keys kept (further new keys are counted under `"(other)"`).
const MAX_KEYS: usize = 512;

static CENSUS: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Count one occurrence of `key`.
pub fn note(key: impl FnOnce() -> String) {
    let k = key();
    let mut m = CENSUS.lock().unwrap_or_else(|p| p.into_inner());
    if m.len() >= MAX_KEYS && !m.contains_key(&k) {
        *m.entry("(other)".into()).or_insert(0) += 1;
        return;
    }
    *m.entry(k).or_insert(0) += 1;
}

/// The counts so far.
pub fn snapshot() -> BTreeMap<String, u64> {
    CENSUS.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// `true` for the first `limit` calls at `site` (for "log the first uses" lines).
pub fn first(site: &AtomicU32, limit: u32) -> bool {
    site.load(Ordering::Relaxed) < limit && site.fetch_add(1, Ordering::Relaxed) < limit
}

/// A float as the census prints it: exact for the common round values, 6 significant digits
/// otherwise, and the bit pattern for values that are not finite.
pub fn f(v: f32) -> String {
    if v.is_finite() { format!("{v}") } else { format!("bits:{:#010x}", v.to_bits()) }
}

/// Census key of a `D3D12_RASTERIZER_DESC`'s depth-bias fields (`None` when too short).
pub fn rasterizer_key(r: &[u8]) -> Option<String> {
    let u = |o: usize| r.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    Some(format!(
        "rasterizer-desc fill={} cull={} bias={} clamp={} slope={}",
        u(0)?,
        u(4)?,
        u(12)? as i32,
        f(f32::from_bits(u(16)?)),
        f(f32::from_bits(u(20)?))
    ))
}

/// Census key of the depth-bounds dword of a `D3D12_DEPTH_STENCIL_DESC1` (offset 52).
pub fn depth_stencil_key(d: &[u8]) -> Option<String> {
    let u = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    Some(format!("depth-stencil-desc depth={} write={} func={} stencil={} bounds_dword={:#x}", u(0)?, u(4)?, u(8)?, u(12)?, u(52)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_name_the_bias_and_bounds_fields() {
        let mut r = [0u8; 44];
        r[0..4].copy_from_slice(&3u32.to_le_bytes());
        r[4..8].copy_from_slice(&1u32.to_le_bytes());
        r[12..16].copy_from_slice(&(-100i32).to_le_bytes());
        r[16..20].copy_from_slice(&0.5f32.to_le_bytes());
        r[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(rasterizer_key(&r).unwrap(), format!("rasterizer-desc fill=3 cull=1 bias=-100 clamp=0.5 slope=bits:{:#010x}", f32::NAN.to_bits()));
        assert_eq!(rasterizer_key(&r[..20]), None);
        let mut d = [0u8; 56];
        d[0] = 1;
        d[8] = 7;
        d[52] = 1;
        assert_eq!(depth_stencil_key(&d).unwrap(), "depth-stencil-desc depth=1 write=0 func=7 stencil=0 bounds_dword=0x1");
        assert_eq!(depth_stencil_key(&d[..52]), None);
    }

    #[test]
    fn first_is_true_limit_times() {
        let site = AtomicU32::new(0);
        assert_eq!((0..10).filter(|_| first(&site, 3)).count(), 3);
    }
}
