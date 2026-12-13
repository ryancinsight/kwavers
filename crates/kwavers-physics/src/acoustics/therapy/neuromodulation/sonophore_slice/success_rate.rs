//! The calibrated population success-rate logistic (Plaksin et al. 2014,
//! Appendix Eq. A1) and its inverse.

use super::NiceParameters;

/// Population success rate [%] for a model response of `n_spikes` action
/// potentials, through the calibrated logistic of Plaksin et al. (2014,
/// Appendix Eq. A1): `R_sr(N) = 100/(1 + e^{β₀+β₁N})`, with `β₀, β₁` from
/// Table SI. The calibration was performed on King et al. (2013) data at
/// 0.5 MHz (points (28.7 %, N = 34) and (52.9 %, N = 45)); it is *not*
/// fitted to Ye et al.
#[must_use]
pub fn success_rate_percent(n_spikes: usize, params: &NiceParameters) -> f64 {
    let x = params.beta0 + params.beta1 * n_spikes as f64;
    100.0 / (1.0 + x.exp())
}

/// Smallest AP count whose success rate reaches `rate_percent`, under the
/// Eq. A1 logistic. `None` if the rate is outside (0, 100) or unreachable.
#[must_use]
pub fn spikes_for_success_rate(rate_percent: f64, params: &NiceParameters) -> Option<usize> {
    if !(rate_percent > 0.0 && rate_percent < 100.0) || params.beta1 >= 0.0 {
        return None;
    }
    // Solve β₀+β₁N = ln(100/rate − 1) for N, then take the ceiling and
    // verify against the logistic itself (guards the rounding direction).
    let n_real = ((100.0 / rate_percent - 1.0).ln() - params.beta0) / params.beta1;
    let mut n = n_real.ceil().max(0.0) as usize;
    while success_rate_percent(n, params) < rate_percent {
        n += 1;
    }
    while n > 0 && success_rate_percent(n - 1, params) >= rate_percent {
        n -= 1;
    }
    Some(n)
}
