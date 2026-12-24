//! Pre-computed KZK backward sub-step gains for
//! [`BackwardAbsorption::Compensate`](super::BackwardAbsorption::Compensate)
//! (#1841): the solver-neutral [`AbsorptionCompensation`] band limit applied
//! to the KZK per-bin power-law rates for the Strang dz/2 and dz sub-steps.

use super::spectral_helpers::folded_frequency_hz;
use super::AbsorptionCompensation;

/// Pre-computed backward sub-step gains (one entry per retarded-time bin).
#[derive(Debug, Clone)]
pub(super) struct BackwardGain {
    /// Signed log-gain rate `s(f_k)·α(f_k)` in Np/m.
    rate: Vec<f64>,
    /// `exp(rate·dz/2)`, the Strang half step.
    pub(super) half: Vec<f64>,
    /// `exp(rate·dz)`, the full step.
    pub(super) full: Vec<f64>,
    /// Resolved cutoff frequency (Hz).
    pub(super) cutoff_hz: f64,
}

impl BackwardGain {
    /// Build the gains from the per-bin forward rates `α(f_k)`
    /// ([`power_law_bin_rates`](super::spectral_helpers::power_law_bin_rates) for `α(f) = alpha0_np·f^power`, bin spacing
    /// `1/(nt·dt)` with `nt = rates.len()`) over a grid of `nz` steps of `dz`.
    pub(super) fn new(
        compensation: &AbsorptionCompensation,
        rates: &[f64],
        alpha0_np: f64,
        power: f64,
        dt: f64,
        dz: f64,
        nz: usize,
    ) -> Self {
        let path_length = nz as f64 * dz;
        let cutoff_hz = compensation.cutoff_hz(alpha0_np, power, path_length);
        let nt = rates.len();
        let rate: Vec<f64> = rates
            .iter()
            .enumerate()
            .map(|(k, &alpha)| {
                compensation.rate(
                    folded_frequency_hz(k, nt, dt),
                    alpha,
                    cutoff_hz,
                    path_length,
                )
            })
            .collect();
        let half = Self::mask(&rate, 0.5 * dz);
        let full = Self::mask(&rate, dz);
        Self {
            rate,
            half,
            full,
            cutoff_hz,
        }
    }

    /// Gain mask `exp(rate·step_length)` for an arbitrary step length.
    pub(super) fn exact(&self, step_length: f64) -> Vec<f64> {
        Self::mask(&self.rate, step_length)
    }

    fn mask(rate: &[f64], step_length: f64) -> Vec<f64> {
        rate.iter().map(|&r| (r * step_length).exp()).collect()
    }
}

#[cfg(test)]
mod tests;
