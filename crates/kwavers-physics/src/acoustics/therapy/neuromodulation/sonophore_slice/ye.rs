//! Scoring the slice against the Ye et al. (2016) in vivo protocol: spike
//! counts and excitation thresholds under 80 ms CW pulses.

use super::super::bls::BilayerSonophoreDynamic;
use super::{
    simulate_sonophore_slice, simulate_sonophore_sonic, NiceParameters, SliceConfig,
    SonicSliceConfig, TensionGatedChannel,
};

/// Ye et al. (2016) sonication duration: fixed 80 ms CW pulses
/// (experiments B–E).
pub const YE_PULSE_MS: f64 = 80.0;

/// Sonication onset used for the Ye protocol runs \[ms\] (a short rest
/// window precedes the pulse so the neuron starts from its resting state).
pub const YE_ONSET_MS: f64 = 5.0;

/// Total simulated duration for the Ye protocol runs \[ms\]: the 80 ms pulse
/// plus a post-stimulus window in which the characteristic post-stimulus
/// AP and the during-pulse spike train complete.
pub const YE_T_END_MS: f64 = 150.0;

/// Surrounding-medium viscosity above which the sonophore is integrated
/// with the overdamped reduction rather than the full ODE [Pa·s]. The
/// two integrators have complementary measured failure regimes (see
/// [`BilayerSonophoreDynamic::with_flow_parameters_overdamped`]): the
/// full ODE's step budget truncates at high viscosity, and the
/// reduction's stepper is wall-pinned at low viscosity. 0.05 Pa·s sits
/// between the Table SI value (7×10⁻⁴) and the fitted band (0.20–0.35).
pub const OVERDAMPED_MU_L_MIN_PA_S: f64 = 0.05;

/// Build the Ye-protocol sonophore source for `params`, selecting the
/// mechanical integrator by viscosity regime (full ODE at Table
/// SI/reference viscosities, overdamped reduction for the augmented
/// set).
pub(super) fn ye_source(
    params: &NiceParameters,
    freq_mhz: f64,
    pressure_pa: f64,
) -> BilayerSonophoreDynamic {
    let flow = params.flow_parameters();
    if flow.mu_l_pa_s >= OVERDAMPED_MU_L_MIN_PA_S {
        BilayerSonophoreDynamic::with_flow_parameters_overdamped(
            params.cm0_uf_cm2,
            freq_mhz,
            pressure_pa,
            params.v_rest_mv,
            flow,
        )
    } else {
        BilayerSonophoreDynamic::with_flow_parameters(
            params.cm0_uf_cm2,
            freq_mhz,
            pressure_pa,
            params.v_rest_mv,
            flow,
        )
    }
}

/// AP count of the Table SI RS neuron under the Ye et al. protocol
/// (80 ms CW pulse) at carrier `freq_mhz` and peak pressure
/// `pressure_pa`, with the sonophore integrated under `params`.
///
/// The membrane engine is the cycle-averaged SONIC integrator
/// ([`simulate_sonophore_sonic`], slow step 5 µs, 64 samples per cycle):
/// the carrier-resolved `V`-form integration is numerically unstable at
/// the augmented capacitance swing (see that function's note).
#[must_use]
pub fn ye_spike_count(
    params: &NiceParameters,
    freq_mhz: f64,
    pressure_pa: f64,
    channel: Option<TensionGatedChannel>,
) -> usize {
    let source = ye_source(params, freq_mhz, pressure_pa);
    let cfg = SonicSliceConfig {
        channel,
        i_bias_ua_cm2: 0.0,
        dt_ms: 5.0e-3,
        cycle_samples: 64,
        onset_ms: YE_ONSET_MS,
        offset_ms: YE_ONSET_MS + YE_PULSE_MS,
        t_end_ms: YE_T_END_MS,
    };
    let trace = simulate_sonophore_sonic(&cfg, &params.membrane(), params.v_rest_mv, &source);
    trace
        .spike_times_ms
        .iter()
        .filter(|&&t| t >= YE_ONSET_MS)
        .count()
}

/// Carrier-resolved variant of [`ye_spike_count`] (`samples_per_cycle`
/// sets the step, `dt = period / samples_per_cycle`). Retained for
/// cross-checks at benign conditions, where it agrees with the SONIC
/// engine; at strong drives its explicit `V`-form integration can
/// diverge (see [`simulate_sonophore_sonic`]).
#[must_use]
pub fn ye_spike_count_carrier_resolved(
    params: &NiceParameters,
    freq_mhz: f64,
    pressure_pa: f64,
    channel: Option<TensionGatedChannel>,
    samples_per_cycle: f64,
) -> usize {
    let source = ye_source(params, freq_mhz, pressure_pa);
    let period_ms = 1.0 / (1.0e3 * freq_mhz);
    let cfg = SliceConfig {
        membrane: params.membrane(),
        v_rest_mv: params.v_rest_mv,
        channel,
        i_bias_ua_cm2: 0.0,
        dt_ms: period_ms / samples_per_cycle,
        onset_ms: YE_ONSET_MS,
        offset_ms: YE_ONSET_MS + YE_PULSE_MS,
        t_end_ms: YE_T_END_MS,
    };
    let trace = simulate_sonophore_slice(&cfg, &source);
    trace
        .spike_times_ms
        .iter()
        .filter(|&&t| t >= YE_ONSET_MS)
        .count()
}

/// Excitation threshold under the Ye protocol: the smallest peak pressure
/// \[Pa\] at which the model AP count reaches `n_target`, found by
/// bisection (the dose–response is assumed monotone, as in
/// [`super::analysis::ThresholdQuery`](super::super::analysis::ThresholdQuery)). The bracket is expanded
/// geometrically from 100 kPa up to a 6 MPa ceiling. Returns the
/// threshold pressure and the AP count at it, or `None` if the ceiling
/// does not reach `n_target` spikes.
#[must_use]
pub fn ye_threshold_pressure_pa(
    params: &NiceParameters,
    freq_mhz: f64,
    n_target: usize,
    channel: Option<TensionGatedChannel>,
) -> Option<(f64, usize)> {
    let count = |p: f64| ye_spike_count(params, freq_mhz, p, channel);
    let mut lo = 1.0e3;
    if count(lo) >= n_target {
        return Some((lo, count(lo)));
    }
    let mut hi = 1.0e5;
    let ceiling = 6.0e6;
    while count(hi) < n_target {
        lo = hi;
        hi *= 2.0;
        if hi > ceiling {
            return None;
        }
    }
    // Invariant: count(lo) < n_target <= count(hi).
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if count(mid) >= n_target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some((hi, count(hi)))
}
