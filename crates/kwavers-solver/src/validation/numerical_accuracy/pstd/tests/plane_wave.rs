//! PSTD plane-wave phase after one period (#1883).
//!
//! The former bound, `phase_error < π/4` after one wavelength, admitted a
//! phase-speed error up to 12.5 %: after one period a speed off by `δ` shows
//! `2π·|δ|`. The k-space PSTD is exact for this wave (see `eigenmode`), so the
//! bound sits at `1e-3` rad (a 0.016 % speed error) with a negative control.

use super::eigenmode::plane_wave_phase_error;

/// 16 points per wavelength, four wavelengths, CFL 0.25: 64 steps is one
/// period.
fn one_period(speed_scale: f64) -> (f64, f64) {
    plane_wave_phase_error(16, 4, 0.25, 64, speed_scale)
}

#[test]
fn test_pstd_plane_wave_accuracy() {
    let (phase, amplitude) = one_period(1.0);
    assert!(phase.abs() < 1e-3, "phase error {phase:.3e} rad");
    assert!((amplitude - 1.0).abs() < 1e-3, "amplitude {amplitude}");
}

/// A 1 % sound-speed error is `2π·0.01 ≈ 0.063` rad after one period.
#[test]
fn plane_wave_check_detects_a_one_percent_speed_error() {
    for scale in [0.99, 1.01] {
        let (phase, _) = one_period(scale);
        assert!(phase.abs() > 0.05, "c × {scale}: {phase:.3e} rad");
    }
}
