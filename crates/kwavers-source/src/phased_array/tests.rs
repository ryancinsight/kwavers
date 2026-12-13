//! Tests for the phased-array abstraction.
//!
//! The phase-law tests pin the sign and azimuth conventions against
//! hand-computed values: each fails if the focusing sign flips (the
//! array-validation anti-focusing error) or if the helical azimuth is
//! measured about the wrong centre or with the wrong handedness. The
//! lowering tests pin the solver's Fortran point ordering: each fails if
//! slots are emitted in element order or C order instead.

use super::{
    wavenumber, ArrayElement, Directivity, DriveWaveform, PhaseLaw, PhasedArray, RingSpec,
};
use kwavers_grid::Grid;
use kwavers_signal::SignalWindowType;
use std::f64::consts::{PI, TAU};

const K: f64 = TAU * 1.0e6 / 1500.0; // 1 MHz in water

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual {actual}, expected {expected}, tol {tol}"
    );
}

mod aperture;
mod lowering;
mod phase_law;
mod waveform;
