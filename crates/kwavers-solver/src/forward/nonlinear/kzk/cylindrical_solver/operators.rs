//! Internal absorption and nonlinear sub-operators for the cylindrical KZK solver.

use kwavers_math::fft::{fft_1d_complex_slice_inplace, ifft_1d_complex_slice_inplace, Complex64};
use leto::Array2;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

use super::CylindricalKZKConfig;
use crate::forward::nonlinear::kzk::spectral_helpers::{attenuation_mask, power_law_bin_rates};
#[derive(Debug)]
pub(super) struct CylindricalAbsorption {
    config: CylindricalKZKConfig,
    h_mask_half: Vec<f64>,
    h_mask_full: Vec<f64>,
}

impl CylindricalAbsorption {
    #[must_use]
    pub(super) fn new(config: &CylindricalKZKConfig) -> Self {
        // dB/(cm·MHz^y) → Np/(m·Hz^y) through the single owner beside
        // `PowerLawAbsorption` (KW-POWER-LAW-INVERSE-FORMS).
        let alpha0_np = kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m_hz(
            config.alpha0,
            config.alpha_power,
        );
        let rates = power_law_bin_rates(alpha0_np, config.alpha_power, config.nt, config.dt);
        let h_mask_half = attenuation_mask(&rates, config.dz * 0.5);
        let h_mask_full = attenuation_mask(&rates, config.dz);

        Self {
            config: config.clone(),
            h_mask_half,
            h_mask_full,
        }
    }

    pub(super) fn apply(&mut self, pressure: &mut Array2<Complex64>, step_size: f64) {
        let h_mask = if self.config.dz.mul_add(-0.5, step_size).abs() <= self.config.dz * 1.0e-10 {
            &self.h_mask_half
        } else {
            &self.h_mask_full
        };

        let series = pressure
            .as_slice_mut()
            .expect("invariant: cylindrical KZK pressure is standard-layout");
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            series,
            self.config.nt,
            |_, series| {
                fft_1d_complex_slice_inplace(series);
                for (mode, &factor) in series.iter_mut().zip(h_mask) {
                    *mode *= factor;
                }
                ifft_1d_complex_slice_inplace(series);
            },
        );
    }
}

#[derive(Debug)]
pub(super) struct CylindricalNonlinear {
    beta: f64,
    config: CylindricalKZKConfig,
}

impl CylindricalNonlinear {
    #[must_use]
    pub(super) fn new(config: &CylindricalKZKConfig) -> Self {
        Self {
            beta: 1.0 + config.b_over_a / 2.0,
            config: config.clone(),
        }
    }

    /// Advance each waveform by `β/(2ρ₀c₀³) ∂(Re p)²/∂τ · step_size`, with a
    /// periodic central difference of the waveform before the step.
    pub(super) fn apply(&self, pressure: &mut Array2<Complex64>, step_size: f64) {
        let config = &self.config;
        let coeff = self.beta * step_size / (2.0 * config.rho0 * config.c0.powi(3));
        let values = pressure
            .as_slice_mut()
            .expect("invariant: cylindrical KZK pressure is standard-layout");
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(values, config.nt, |_, series| {
            let last = series.len() - 1;
            let first = series[0].re;
            let mut previous = series[last].re;
            for t in 0..=last {
                let own = series[t].re;
                let next = if t == last { first } else { series[t + 1].re };
                let dp2_dt = (next * next - previous * previous) / (2.0 * config.dt);
                series[t].re = own + coeff * dp2_dt;
                previous = own;
            }
        });
    }
}
