use eunomia::Complex;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

use kwavers_core::traversal::zip_mut;

use super::SpatiallyVaryingAbsorption;
use kwavers_core::constants::numerical::TWO_PI;

impl SpatiallyVaryingAbsorption {
    #[must_use]
    pub fn absorption_at_point(&self, i: usize, j: usize, k: usize, frequency: f64) -> f64 {
        let alpha_0 = self.alpha_0_field[[i, j, k]];
        let gamma = self.gamma_field[[i, j, k]];

        let freq_ratio = frequency / self.f_ref;
        let mut alpha = alpha_0 * freq_ratio.powf(gamma);

        if let Some(ref temp_field) = self.temperature_field {
            let temp = temp_field[[i, j, k]];
            let delta_t = temp - self.reference_temperature;
            alpha *= self.temperature_coefficient.mul_add(delta_t, 1.0);
        }

        alpha
    }

    #[must_use]
    pub fn compute_absorption_field(&self, frequency: f64) -> Array3<f64> {
        let [nx, ny, nz] = self.alpha_0_field.shape();
        let mut alpha_field = Array3::zeros([nx, ny, nz]);

        let freq_ratio = frequency / self.f_ref;

        zip_mut(
            alpha_field.view_mut(),
            (self.alpha_0_field.view(), self.gamma_field.view()),
            |alpha, (&alpha_0, &gamma)| {
                *alpha = alpha_0 * freq_ratio.powf(gamma);
            },
        );

        if let Some(ref temp_field) = self.temperature_field {
            let ref_temp = self.reference_temperature;
            let temp_coeff = self.temperature_coefficient;
            zip_mut(alpha_field.view_mut(), temp_field.view(), |alpha, &temp| {
                let delta_t = temp - ref_temp;
                *alpha *= temp_coeff.mul_add(delta_t, 1.0);
            });
        }

        alpha_field
    }
    /// Apply frequency domain.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn apply_frequency_domain(
        &self,
        field: &mut Array3<Complex<f64>>,
        frequency: f64,
        dx: f64,
    ) -> KwaversResult<()> {
        if field.shape() != self.alpha_0_field.shape() {
            return Err(KwaversError::InvalidInput(
                "Field dimension mismatch".to_owned(),
            ));
        }

        let alpha_field = self.compute_absorption_field(frequency);

        zip_mut(field.view_mut(), alpha_field.view(), |f, &alpha| {
            let attenuation = (-alpha * dx).exp();
            *f *= attenuation;
        });

        Ok(())
    }
    /// Apply directional.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn apply_directional(
        &self,
        field: &mut Array3<Complex<f64>>,
        frequency: f64,
        ds: f64,
        axis: usize,
    ) -> KwaversResult<()> {
        if axis > 2 {
            return Err(KwaversError::InvalidInput(format!(
                "Invalid axis {}, must be 0, 1, or 2",
                axis
            )));
        }

        let alpha_field = self.compute_absorption_field(frequency);

        zip_mut(field.view_mut(), alpha_field.view(), |f, &alpha| {
            let attenuation = (-alpha * ds / 3.0_f64.sqrt()).exp();
            *f *= attenuation;
        });

        Ok(())
    }
    /// Phase velocity field.
    ///
    /// Kramers–Kronig dispersion companion to the power-law absorption
    /// `α(x, f) = α₀(x) · (f / f_ref)^γ(x)`:
    ///
    /// ```text
    /// c(x, f) = c₀(x) / (1 + c₀(x) · tan(πγ/2) · α(x, f) / ω)
    /// ```
    ///
    /// with `ω = 2πf` and `α(x, f)` the absorption at the evaluation
    /// frequency (not `α₀` itself: `α₀` is defined at `f_ref` and is not
    /// a per-(rad/s)^γ prefactor). At `γ = 1` the tangent diverges and
    /// the Szabo limit is logarithmic, taken against the same
    /// per-(rad/s)^γ prefactor `a = α₀/ω_ref^γ` used by the
    /// Kramers–Kronig relation in `kwavers-physics`:
    ///
    /// ```text
    /// c(x, f) = c₀(x) / (1 − c₀(x) · (2/π) · a · ln(ω/ω_ref))   (γ = 1)
    /// ```
    ///
    /// The logarithmic branch is used for `|γ − 1| < 1e-6`.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn phase_velocity_field(
        &self,
        frequency: f64,
        c0_field: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        if !self.dispersion_correction {
            return Ok(c0_field.clone());
        }

        if c0_field.shape() != self.alpha_0_field.shape() {
            return Err(KwaversError::InvalidInput(
                "Sound speed field dimension mismatch".to_owned(),
            ));
        }

        let [nx, ny, nz] = c0_field.shape();
        let mut c_field = Array3::zeros([nx, ny, nz]);

        let omega = TWO_PI * frequency;
        let omega_ref = TWO_PI * self.f_ref;
        let freq_ratio = frequency / self.f_ref;

        zip_mut(
            c_field.view_mut(),
            (
                c0_field.view(),
                self.alpha_0_field.view(),
                self.gamma_field.view(),
            ),
            |c, (&c0, &alpha_0, &gamma)| {
                let dispersion = if (gamma - 1.0).abs() < 1e-6 {
                    // γ = 1 Szabo limit: −(2/π)·a·ln(ω/ω_ref) with
                    // a = α₀/ω_ref^γ the per-(rad/s)^γ prefactor.
                    let a = alpha_0 / omega_ref.powf(gamma);
                    -(2.0 / std::f64::consts::PI) * a * (omega / omega_ref).ln()
                } else {
                    let tan_term = (std::f64::consts::PI * gamma / 2.0).tan();
                    let alpha_omega = alpha_0 * freq_ratio.powf(gamma);
                    tan_term * alpha_omega / omega
                };
                *c = c0 / c0.mul_add(dispersion, 1.0);
            },
        );

        Ok(c_field)
    }
}
