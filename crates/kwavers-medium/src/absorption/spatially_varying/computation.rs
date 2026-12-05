use eunomia::Complex;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

use kwavers_core::traversal::zip_mut;

use super::super::dispersion::power_law_phase_velocity;
use super::SpatiallyVaryingAbsorption;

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
    /// Phase velocity at `frequency` in Hz.
    ///
    /// The supplied sound-speed field is the low-frequency limit, matching
    /// the PSTD power-law dispersion convention. Lossy exponents at or below
    /// one require an explicit positive speed anchor; use
    /// [Self::phase_velocity_field_with_speed_reference] for those models or
    /// for sound speeds measured at a nonzero frequency.
    ///
    /// # Errors
    /// Returns an error if a field shape or the dispersion inputs are invalid.
    pub fn phase_velocity_field(
        &self,
        frequency: f64,
        reference_speed_field: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        self.phase_velocity_field_with_speed_reference(frequency, 0.0, reference_speed_field)
    }

    /// Phase velocity with separate attenuation and sound-speed anchors.
    ///
    /// The sound-speed anchor and evaluation frequency are in Hz. A zero
    /// sound-speed anchor uses the low-frequency speed convention for lossy
    /// exponents above one. For the logarithmic exponent-one case, supply
    /// a positive sound-speed anchor. The attenuation includes any configured
    /// temperature correction. See [super::super::dispersion::power_law_phase_velocity].
    ///
    /// # Errors
    /// Returns an error for mismatched fields, invalid frequencies or
    /// coefficients, or a nonpositive/nonfinite phase velocity.
    pub fn phase_velocity_field_with_speed_reference(
        &self,
        frequency: f64,
        speed_reference_hz: f64,
        reference_speed_field: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        if !self.dispersion_correction {
            return Ok(reference_speed_field.clone());
        }

        if reference_speed_field.shape() != self.alpha_0_field.shape() {
            return Err(KwaversError::InvalidInput(
                "Sound speed field dimension mismatch".to_owned(),
            ));
        }

        let attenuation = if self.temperature_field.is_some() {
            std::borrow::Cow::Owned(self.compute_absorption_field(self.f_ref))
        } else {
            std::borrow::Cow::Borrowed(&self.alpha_0_field)
        };
        let mut c_field = Array3::zeros(self.alpha_0_field.shape());

        zip_mut(
            c_field.view_mut(),
            (
                reference_speed_field.view(),
                attenuation.view(),
                self.gamma_field.view(),
            ),
            |c, (&reference_speed, &alpha, &gamma)| {
                *c = power_law_phase_velocity(
                    frequency,
                    speed_reference_hz,
                    reference_speed,
                    self.f_ref,
                    alpha,
                    gamma,
                )
                .unwrap_or(f64::NAN);
            },
        );

        if c_field.iter().any(|speed| speed.is_nan()) {
            return Err(KwaversError::InvalidInput(
                "Power-law dispersion inputs must yield a finite, positive phase velocity"
                    .to_owned(),
            ));
        }

        Ok(c_field)
    }
}
