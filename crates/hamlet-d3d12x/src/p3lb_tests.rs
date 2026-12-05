//! Milestone 6 phase 3L-B: polygon offset (`PA_SU_SC_MODE_CNTL` bits 11 / 12 and
//! `RSSetDepthBiasX`).

use crate::cmd::depth_bias_is_set;
use crate::gpu::poly_offset_enabled;
use hamlet_vk::GraphicsState;

/// The value every sampled VS/PS packet of the title carries (`0x0020_1a40`) has both enables.
#[test]
fn polygon_offset_enable_bits() {
    assert!(poly_offset_enabled(0x0020_1a40));
    assert!(poly_offset_enabled(1 << 11) && poly_offset_enabled(1 << 12));
    assert!(!poly_offset_enabled(0x0020_0242), "cull / fill bits alone");
}

/// Zero or non-finite values do not switch the dynamic depth bias on.
#[test]
fn only_a_real_bias_counts() {
    assert!(!depth_bias_is_set(0.0, 0.0));
    assert!(!depth_bias_is_set(f32::NAN, 1.0) && !depth_bias_is_set(1.0, f32::INFINITY));
    assert!(depth_bias_is_set(-16.0, 0.0) && depth_bias_is_set(0.0, 1.5));
}

/// `depth_bias` shares the `depth_clip` byte of the recipe layout: states recorded before the
/// flag existed read back unchanged, and the flag survives a round trip.
#[test]
fn depth_bias_round_trips_in_the_recipe_bytes() {
    let plain = GraphicsState { depth_clip: true, ..Default::default() };
    let bytes = plain.to_bytes();
    assert_eq!(bytes[70], 1, "old layout: depth_clip only");
    assert_eq!(GraphicsState::from_bytes(&bytes), Some(plain));
    for depth_clip in [false, true] {
        let s = GraphicsState { depth_clip, depth_bias: true, ..Default::default() };
        assert_eq!(GraphicsState::from_bytes(&s.to_bytes()), Some(s));
        assert_ne!(s.to_bytes(), GraphicsState { depth_bias: false, ..s }.to_bytes());
    }
}
