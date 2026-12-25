//! Broadband dispersive diffraction operator for the KZK equation.
//!
//! ## Motivation
//!
//! Nonlinear propagation generates harmonics at nf₀. The standard single-k₀
//! diffraction operators (`Parabolic`, `WideAngle`, Padé) all apply the same
//! phase velocity c₀ to every temporal frequency, introducing a phase error
//! of O((n−1)²) for the nth harmonic. For 30% bandwidth the third harmonic
//! accumulates ~26% phase error per Rayleigh distance.
//!
//! ## Transfer function
//!
//! For each temporal frequency bin ω_k:
//!
//! ```text
//! k_n = ω_k / c₀
//! H(k_T, ω_k) = exp(i (kz_k − k_n) Δz)
//! kz_k = √(k_n² − k_T²)        for k_T ≤ k_n (propagating)
//! kz_k = i√(k_T² − k_n²)       for k_T > k_n  (evanescent → decay)
//! ```
//!
//! This is the exact Helmholtz propagator evaluated per temporal harmonic,
//! equivalent to `WideAngle` at each frequency independently.
//!
//! ## Computational cost
//!
//! As many transverse transforms as a single-k₀ scheme, plus one temporal
//! transform pair per waveform and one factor per mode and temporal bin. Use only
//! when pulse bandwidth > ~20% or 3rd-harmonic accuracy matters.
//!
//! ## References
//!
//! - Zemp RJ, Tavakkoli J, Cobbold RS (2003). "Modeling of nonlinear
//!   ultrasound propagation in tissue from array transducers."
//!   J. Acoust. Soc. Am. 113(1), 139–152. DOI: 10.1121/1.1528926
//! - Huijssen J, Verweij MD (2010). J. Acoust. Soc. Am. 127(1), 33–44.

use std::fmt;

use kwavers_math::fft::{fft_1d_complex_slice_inplace, ifft_1d_complex_slice_inplace, Complex64};
use leto::Array3;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

use super::spectral_helpers::{folded_omega, wavenumber_vec};
use super::transverse_diffraction::evanescent;
use super::transverse_lanes::TransverseLanes;
use super::KZKConfig;

/// Broadband exact Helmholtz diffraction operator applied per temporal bin.
pub struct BroadbandDiffractionOperator {
    /// `k_x²` and `k_y²` (rad²/m²).
    kx2: Vec<f64>,
    ky2: Vec<f64>,
    /// `|ω|/c₀` (rad/m) of each temporal bin.
    wavenumbers: Vec<f64>,
    lanes: TransverseLanes,
}

impl fmt::Debug for BroadbandDiffractionOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BroadbandDiffractionOperator")
            .field("shape", &self.lanes.shape())
            .field("bins", &self.wavenumbers.len())
            .finish_non_exhaustive()
    }
}

impl BroadbandDiffractionOperator {
    /// Create a new broadband dispersive diffraction operator.
    #[must_use]
    pub fn new(config: &KZKConfig) -> Self {
        let squares =
            |n| -> Vec<f64> { wavenumber_vec(n, config.dx).iter().map(|k| k * k).collect() };
        Self {
            kx2: squares(config.nx),
            ky2: squares(config.ny),
            wavenumbers: (0..config.nt)
                .map(|bin| folded_omega(bin, config.nt, config.dt) / config.c0)
                .collect(),
            lanes: TransverseLanes::new(config.nx, config.ny),
        }
    }

    /// Apply the broadband diffraction update to the full `[nx, ny, nt]` field.
    ///
    /// The field holds its own temporal spectrum between the two temporal
    /// transforms, while each bin is filtered in the transverse plane.
    ///
    /// # Panics
    ///
    /// Panics if the field is not in standard layout or its shape differs from
    /// the configured grid.
    pub fn apply_complex_full(&mut self, field: &mut Array3<Complex64>, step_size: f64) {
        let nt = self.wavenumbers.len();
        assert_eq!(field.shape()[2], nt, "KZK broadband diffraction samples");
        let values = field
            .as_slice_mut()
            .expect("invariant: broadband diffraction field is standard-layout");
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(values, nt, |_, series| {
            fft_1d_complex_slice_inplace(series);
        });

        let (kx2, ky2, wavenumbers) = (&self.kx2, &self.ky2, &self.wavenumbers);
        // The constant bin does not propagate, so filtering starts at bin 1.
        self.lanes.filter_field(values, nt, 1, |bin, y, column| {
            let nx = column.len();
            let k = wavenumbers[bin];
            for x in 0..=nx / 2 {
                let factor = transfer(kx2[x] + ky2[y], k, step_size, bin, nt);
                column[x] *= factor;
                // The factor is even in k_x.
                if x > 0 && x < nx - x {
                    column[nx - x] *= factor;
                }
            }
        });

        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(values, nt, |_, series| {
            ifft_1d_complex_slice_inplace(series);
        });
    }
}

/// `H(k_T, ω)` of the temporal bin `bin` of `nt` with `k = |ω|/c₀`.
///
/// `H(k_T, −ω) = conj H(k_T, ω)` keeps a real field real. The Nyquist bin is its
/// own mirror image, so it takes the real part.
fn transfer(kt2: f64, k: f64, step_size: f64, bin: usize, nt: usize) -> Complex64 {
    let k2 = k * k;
    if kt2 > k2 {
        return evanescent(kt2, k, step_size);
    }
    let phase = ((k2 - kt2).sqrt() - k) * step_size;
    if 2 * bin == nt {
        Complex64::new(phase.cos(), 0.0)
    } else if 2 * bin > nt {
        Complex64::from_polar(1.0, -phase)
    } else {
        Complex64::from_polar(1.0, phase)
    }
}
