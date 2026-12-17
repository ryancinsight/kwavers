//! Lab-frame angular-spectrum propagation of a complex transverse phasor.
//!
//! # Theorem (phasor propagation)
//!
//! A monochromatic field `p(x, y, z, t) = Re[P(x, y, z) e^{−iωt}]` with
//! transverse spectrum `P̂(k_x, k_y, z)` obeys the Helmholtz equation, whose
//! exact plane-to-plane solution is
//!
//! ```text
//! P̂(k_T, z + d) = P̂(k_T, z) · exp(i k_z d),   k_z = √(k₀² − k_T²)  (k_T ≤ k₀)
//! P̂(k_T, z + d) = P̂(k_T, z) · exp(−√(k_T² − k₀²) d)               (k_T > k₀)
//! ```
//!
//! The transfer function is only meaningful on the complex phasor `P`. A real
//! snapshot `p(x, y, z, t₀)` has a Hermitian spectrum, and multiplying it by
//! `exp(i k_z d)` and keeping `.re` gives `|P|·cos(k_z d)` for each mode: a
//! plane wave would vanish every quarter wavelength (#1430). This operator
//! therefore takes and returns the complex phasor and never truncates it.
//!
//! # References
//!
//! - Goodman JW (2005). *Introduction to Fourier Optics*, 3rd ed., §3.10,
//!   eq. (3-74).
//! - Zeng X, McGough RJ (2008). J. Acoust. Soc. Am. 123(1), 68–76.
//!   DOI: 10.1121/1.2812579

use apollo::{fft_2d_complex_inplace, ifft_2d_complex_inplace, Complex64 as ApolloComplex64};
use kwavers_math::fft::Complex64;
use leto::Array2 as LetoArray2;
use leto::{Array2, ArrayViewMut2};
use moirai_parallel::{enumerate_mut_with, Adaptive};

use super::spectral_helpers::wavenumber_vec;
use super::KZKConfig;
use kwavers_core::constants::numerical::TWO_PI;

/// Lab-frame angular-spectrum propagator for a complex phasor plane.
///
/// **Note** — this operator applies the **lab-frame** propagator
/// `H = exp(i kz Δz)` which accumulates the full axial phase `k₀ Δz`.
/// Inside the KZK **retarded-time** framework the axial plane-wave phase
/// is already factored out; the correct spectral operator there is the
/// **retarded-time form** `H = exp(i (kz − k₀) Δz)`, which is exactly
/// what [`crate::forward::nonlinear::kzk::wide_angle_diffraction::WideAngleDiffractionOperator`]
/// implements.  Use `DiffractionScheme::WideAngle` inside the KZK solver;
/// reserve this struct only for free-space (non-KZK) angular-spectrum
/// propagation in the lab frame.
pub struct AngularSpectrum2D {
    config: KZKConfig,
    kx: Array2<f64>,
    ky: Array2<f64>,
    /// Reusable complex field/spectrum buffer for in-place angular-spectrum propagation.
    scratch: LetoArray2<ApolloComplex64>,
}

impl std::fmt::Debug for AngularSpectrum2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AngularSpectrum2D")
            .field("config", &self.config)
            .field("kx", &self.kx)
            .field("ky", &self.ky)
            .field("scratch", &self.scratch.shape())
            .finish()
    }
}

impl AngularSpectrum2D {
    #[must_use]
    pub fn new(config: &KZKConfig) -> Self {
        let nx = config.nx;
        let ny = config.ny;

        // Create k-space grids
        let mut kx = Array2::zeros((nx, ny));
        let mut ky = Array2::zeros((nx, ny));

        let kx_vals = wavenumber_vec(nx, config.dx);
        let ky_vals = wavenumber_vec(ny, config.dx);

        for i in 0..nx {
            for j in 0..ny {
                kx[[i, j]] = kx_vals[i];
            }
        }

        for j in 0..ny {
            for i in 0..nx {
                ky[[i, j]] = ky_vals[j];
            }
        }

        let scratch = LetoArray2::zeros([nx, ny]);

        Self {
            config: config.clone(),
            kx,
            ky,
            scratch,
        }
    }

    /// Propagate the complex phasor `field` by `distance` (m) in place.
    ///
    /// # Contract
    /// `field` is the complex phasor `P(x, y)` at frequency
    /// `config.frequency`; the physical pressure at phase `ωt` is
    /// `Re[P e^{−iωt}]`. The transfer function is diagonal in transverse
    /// wavenumber space, so a single complex scratch buffer holds the field,
    /// its spectrum and the inverse-transformed result with no allocation.
    /// Propagating modes keep their magnitude (|H| = 1); evanescent modes
    /// decay as `exp(−√(k_T² − k₀²)·d)`.
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn propagate(&mut self, field: &mut ArrayViewMut2<Complex64>, distance: f64) {
        let k0 = TWO_PI * self.config.frequency / self.config.c0;

        let scratch = self
            .scratch
            .as_slice_mut()
            .expect("invariant: KZK angular-spectrum scratch is standard-layout");
        if let Some(field_values) = field.as_slice() {
            enumerate_mut_with::<Adaptive, _, _>(scratch, |idx, s| {
                let value = field_values[idx];
                *s = ApolloComplex64::new(value.re, value.im);
            });
        } else {
            for (s, &value) in scratch.iter_mut().zip(field.as_view().iter()) {
                *s = ApolloComplex64::new(value.re, value.im);
            }
        }

        fft_2d_complex_inplace(&mut self.scratch);

        let kx = self
            .kx
            .as_slice()
            .expect("invariant: KZK angular-spectrum kx is standard-layout");
        let ky = self
            .ky
            .as_slice()
            .expect("invariant: KZK angular-spectrum ky is standard-layout");
        let scratch = self
            .scratch
            .as_slice_mut()
            .expect("invariant: KZK angular-spectrum scratch is standard-layout");
        enumerate_mut_with::<Adaptive, _, _>(scratch, |idx, value| {
            let kx = kx[idx];
            let ky = ky[idx];
            let kt2 = kx.mul_add(kx, ky * ky);

            if kt2 < k0 * k0 {
                let kz = (k0 * k0 - kt2).sqrt();
                *value *= ApolloComplex64::from_polar(1.0, kz * distance);
            } else {
                let alpha = (kt2 - k0 * k0).sqrt();
                *value *= (-alpha * distance).exp();
            }
        });

        ifft_2d_complex_inplace(&mut self.scratch);

        let scratch = self
            .scratch
            .as_slice()
            .expect("invariant: KZK angular-spectrum scratch is standard-layout");
        if let Some(field_values) = field.as_mut_slice() {
            enumerate_mut_with::<Adaptive, _, _>(field_values, |idx, out| {
                let value = scratch[idx];
                *out = Complex64::new(value.re, value.im);
            });
        } else {
            for (([_, _], out), value) in field
                .reborrow()
                .indexed_iter_mut()
                .expect("invariant: 2-D field view yields indexed iterator")
                .zip(scratch.iter())
            {
                *out = Complex64::new(value.re, value.im);
            }
        }
    }
}

#[cfg(test)]
mod tests;
