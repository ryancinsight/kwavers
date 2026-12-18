//! k-space PSTD dispersion (#1883).
//!
//! The κ-corrected k-space PSTD has no numerical dispersion in a homogeneous
//! medium with `c_ref = c` (Treeby & Cox 2010, J. Biomed. Opt. 15(2) 021314,
//! §2.3; Tabei, Mast & Waag 2002, J. Acoust. Soc. Am. 111(1) 53, Eq. 18):
//! every mode advances by exactly `ω·Δt = c·k·Δt`. The former test evaluated
//! the second-order finite-difference formula `sin(kΔx/2)/(kΔx/2)` against a
//! bound it always met, without running a solver; finite-difference
//! dispersion belongs with the FDTD tests.

use super::eigenmode::plane_wave_phase_error;

/// Phase error after two periods (or more steps at coarse sampling).
fn phase_error(ppw: usize, speed_scale: f64) -> (f64, f64) {
    // Two wavelengths on the line; ~2 periods of travel at CFL 0.3.
    let steps = ((2 * ppw) as f64 / 0.3).ceil() as usize;
    plane_wave_phase_error(ppw, 2, 0.3, steps, speed_scale)
}

#[test]
fn kspace_pstd_is_dispersion_free_down_to_three_points_per_wavelength() {
    for ppw in [3, 4, 8, 16] {
        let (phase, amplitude) = phase_error(ppw, 1.0);
        assert!(phase.abs() < 1e-9, "PPW {ppw}: phase error {phase:.3e} rad");
        assert!(
            (amplitude - 1.0).abs() < 1e-9,
            "PPW {ppw}: amplitude {amplitude}"
        );
    }
}

/// Negative control: a 0.1 % speed error moves the phase by `2π·0.001` per
/// period travelled, far past the bound above.
#[test]
fn dispersion_check_detects_a_small_speed_error() {
    for ppw in [3, 16] {
        let (phase, _) = phase_error(ppw, 1.001);
        assert!(phase.abs() > 1e-3, "PPW {ppw}: {phase:.3e} rad");
    }
}
