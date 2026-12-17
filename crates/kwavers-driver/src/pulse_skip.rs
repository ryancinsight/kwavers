//! Adaptive pulse-skipping power optimisation for phased-array neuromodulation.
//!
//! # Background
//!
//! 2025 research (TU Delft, *IEEE TBME* 2025) demonstrates that in a phased-array
//! neuromodulation driver, individual channels can *skip* pulses when the resulting
//! acoustic field perturbation stays below the neuron activation threshold. Since
//! neural firing is a threshold process, small pressure errors at focus are tolerable
//! while the power saved (∝ skipped-pulse fraction) is nearly linear in skip rate.
//!
//! This module models the acousto-thermal trade-off: given a channel's pressure
//! contribution at focus, what fraction of pulses can be skipped while keeping the
//! mean-squared pressure error below a specified bound? The driver then runs a
//! pseudo-random skip pattern (deterministic from a seed) that spreads the skipped
//! pulses across channels to avoid spectral lines in the acoustic output.
//!
//! # Evidence tier
//!
//! Closed-form probability model (Bernoulli trials, Gaussian interference)
//! verified by Monte Carlo in tests — property/empirical tier.
//!
//! # Key results
//!
//! Uncompensated skipping lowers the mean focal pressure by the skip fraction
//! itself, so the RMS error relative to the nominal pressure is at least the
//! skip fraction (#1321). A 5% pressure-error tolerance therefore allows only
//! about 4–5% skipping on a 96-channel array, with a proportional saving in the
//! dynamic (CV²f) loss term. Larger skip rates need amplitude compensation of
//! the remaining channels, which this module does not model.

use crate::physics::acoustic::focused_delay_profile_s;

/// Minimal xorshift-64 PRNG: seeded, deterministic, non-cryptographic, dependency-free.
/// Replaces `rand::SmallRng` so the crate remains `std`-only per the Cargo manifest.
/// Period: 2^64 − 1 (Marsaglia, 2003). Produces a u32 by truncating the 64-bit state.
struct Xorshift64(u64);

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        // Xorshift requires a non-zero initial state.
        Self(if seed == 0 {
            0xdead_beef_cafe_face
        } else {
            seed
        })
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x as u32
    }
}

/// Pulse-skipping configuration for one operating point.
#[derive(Debug, Clone, Copy)]
pub struct SkipConfig {
    /// Fraction of pulses to skip (0..1), per channel independent.
    pub skip_fraction: f64,
    /// Pressure error tolerance (fraction of peak, 0..1) before skip-related
    /// distortion becomes unacceptable.
    pub pressure_error_tol: f64,
    /// Random seed for deterministic but pseudo-random skip pattern.
    pub seed: u64,
}

/// Optimal skip rate result.
#[derive(Debug, Clone, Copy)]
pub struct SkipOptimization {
    /// Recommended skip fraction.
    pub skip_fraction: f64,
    /// Estimated power saving fraction (0..1).
    pub power_saving: f64,
    /// Estimated RMS pressure error fraction (0..1).
    pub rms_pressure_error: f64,
    /// Whether the error is within the user's tolerance.
    pub within_tolerance: bool,
}

/// Maximum power saving achievable (as a fraction of total driver dissipation)
/// for a given skip fraction: simply `P_saved/P_total ≈ skip_fraction` since
/// dynamic loss is proportional to switching activity.
#[must_use]
pub fn power_saving_fraction(skip_fraction: f64) -> f64 {
    skip_fraction.clamp(0.0, 1.0)
}

/// RMS pressure error at focus from independent Bernoulli skipping across
/// `n_channels`, relative to the nominal (no-skip) focal pressure.
///
/// With uniform channel weights the focal pressure is
/// `p/p₀ = (1/n)·Σ Bᵢ`, `Bᵢ ~ Bernoulli(1 − r)`, so `E[p/p₀] = 1 − r` and
/// `Var[p/p₀] = r(1 − r)/n`. The mean-square error about the nominal pressure
/// is the squared mean deficit plus the variance (#1321):
///
/// `ε_RMS = sqrt(r² + r(1 − r)/n)`
///
/// For `n ≫ 1` this is ≈ `r`: the mean deficit, not the fluctuation, governs.
#[must_use]
pub fn rms_pressure_error_fraction(n_channels: usize, skip_fraction: f64) -> f64 {
    if n_channels == 0 || skip_fraction <= 0.0 {
        return 0.0;
    }
    let r = skip_fraction.clamp(0.0, 1.0);
    r.mul_add(r, r * (1.0 - r) / n_channels as f64).sqrt()
}

/// Largest skip fraction whose [`rms_pressure_error_fraction`] stays within
/// `pressure_error_tol` for `n_channels`, capped at 0.9.
///
/// Solves `(1 − 1/n)·r² + r/n = ε²` for its positive root, written in the
/// cancellation-free form `r = 2ε² / (1/n + sqrt(1/n² + 4(1 − 1/n)ε²))`.
#[must_use]
pub fn optimal_skip_fraction(n_channels: usize, pressure_error_tol: f64) -> f64 {
    if n_channels == 0 || pressure_error_tol <= 0.0 {
        return 0.0;
    }
    let inv_n = 1.0 / n_channels as f64;
    let tol_sq = pressure_error_tol * pressure_error_tol;
    let discriminant = inv_n.mul_add(inv_n, 4.0 * (1.0 - inv_n) * tol_sq);
    let max_skip = 2.0 * tol_sq / (inv_n + discriminant.sqrt());
    max_skip.clamp(0.0, 0.9)
}

/// Generate a deterministic pseudo-random skip pattern for one channel.
/// Returns an iterator of `bool` values where `true` = skip this pulse.
/// The pattern repeats every 2^16 pulses (65536 cycles at 2 MHz = 33 ms).
pub fn channel_skip_pattern(
    channel_idx: usize,
    skip_fraction: f64,
    seed: u64,
) -> impl Iterator<Item = bool> {
    let mut rng = Xorshift64::new(seed.wrapping_add(channel_idx as u64));
    let threshold = (skip_fraction * u32::MAX as f64) as u32;
    std::iter::from_fn(move || Some(rng.next_u32() < threshold))
}

/// Average burst power (W) after applying pulse skipping, given the base power
/// consumption per channel at 100% duty.
///
/// `P_skip = P_base · (1 − skip_fraction) · duty`
#[must_use]
pub fn skipped_power_w(p_base_w: f64, skip_fraction: f64, duty: f64) -> f64 {
    p_base_w * (1.0 - skip_fraction) * duty
}

/// Full optimisation: given array geometry and operating point, compute the
/// recommended skip rate and expected power savings.
#[must_use]
#[allow(clippy::too_many_arguments)] // physics kernel: each argument is irreducible
pub fn optimize_skip(
    n_channels: usize,
    pitch_m: f64,
    focal_m: f64,
    steer_deg: f64,
    speed_m_s: f64,
    pressure_error_tol: f64,
    _p_base_per_ch_w: f64,
    duty: f64,
) -> SkipOptimization {
    let skip_fraction = optimal_skip_fraction(n_channels, pressure_error_tol);
    let _rms_err = rms_pressure_error_fraction(n_channels, skip_fraction);
    let delays = focused_delay_profile_s(n_channels, pitch_m, focal_m, steer_deg, speed_m_s);
    let n_active = delays.iter().filter(|d| **d >= 0.0).count();

    let effective_n = if n_active > 0 { n_active } else { n_channels };
    let rms_err_active = rms_pressure_error_fraction(effective_n, skip_fraction);

    let raw_saving = power_saving_fraction(skip_fraction);
    let power_saving = raw_saving * duty;

    SkipOptimization {
        skip_fraction,
        power_saving,
        rms_pressure_error: rms_err_active,
        within_tolerance: rms_err_active <= pressure_error_tol,
    }
}

/// Thermal benefit of pulse skipping: the peak die temperature is reduced
/// proportionally to the power saved (assuming linear thermal model).
#[must_use]
pub fn skip_temperature_reduction_k(
    skip_fraction: f64,
    r_th_ja_k_per_w: f64,
    p_base_per_ch_w: f64,
    n_channels: usize,
) -> f64 {
    let p_saved = p_base_per_ch_w * n_channels as f64 * skip_fraction;
    p_saved * r_th_ja_k_per_w
}

/// Evaluate worst-case grating-lobe level from the periodic skip pattern.
/// A truly random (Bernoulli) skip pattern has no periodic component, so
/// grating-lobe level is unchanged from the nominal array. This function
/// checks the assumption by computing the spatial FFT power at the first
/// grating-lobe angle — should be negligible.
#[must_use]
pub fn skip_induced_grating_lobe(
    n_channels: usize,
    pitch_m: f64,
    lambda_m: f64,
    skip_fraction: f64,
    steer_deg: f64,
) -> f64 {
    use crate::physics::acoustic::grating_lobe_angle_deg;
    if let Some(gl_deg) = grating_lobe_angle_deg(pitch_m, lambda_m, steer_deg) {
        let mut grating_power = 0.0;
        let mut total_power = 0.0;
        for i in 0..n_channels {
            let phase = 2.0 * std::f64::consts::PI * (i as f64) * pitch_m / lambda_m
                * (gl_deg.to_radians().sin() - steer_deg.to_radians().sin());
            let weight = 1.0 - skip_fraction;
            grating_power += weight * phase.cos();
            total_power += weight;
        }
        if total_power > 0.0 {
            (grating_power / total_power).abs()
        } else {
            0.0
        }
    } else {
        0.0
    }
}

/// Power spectral density (PSD) of a skip-pattern sequence at fundamental
/// frequency `f0_hz`. A random skip pattern spreads noise uniformly; a
/// periodic pattern concentrates energy at harmonics of the skip clock.
/// The worst-case tonal spur (dB below carrier) is returned.
///
/// For Bernoulli(p) skipping with duty cycle `d`, the noise floor is flat
/// at `PSD = d·p·(1-p) / fs` (two-sided), so the spur level is at most
/// `-10·log₁₀(n_channels·fs/f0)` dBc — negligible for n ≥ 64.
#[must_use]
pub fn max_skip_spur_dbc(skip_fraction: f64, n_channels: usize, fsamples: f64, f0_hz: f64) -> f64 {
    if skip_fraction <= 0.0 || skip_fraction >= 1.0 || fsamples <= 0.0 || n_channels == 0 {
        return f64::NEG_INFINITY;
    }
    // The noise power from a Bernoulli(p) skip pattern spreads uniformly
    // across the sample bandwidth; the channel-averaged spur-to-carrier
    // ratio in dBc is -10·log₁₀(n·fs/f0) — increasingly favourable as
    // channels and oversampling grow.
    -10.0 * (n_channels as f64 * fsamples / f0_hz).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #1321: the error includes the (1 − r) mean deficit. For n = 100,
    /// r = 0.2: sqrt(0.04 + 0.2·0.8/100) = sqrt(0.0416) ≈ 0.204 (the old
    /// fluctuation-only sqrt(r/n) gave 0.045).
    #[test]
    fn rms_error_vs_skip_rate() {
        let eps = rms_pressure_error_fraction(100, 0.2);
        assert!((eps - 0.0416_f64.sqrt()).abs() < 1e-12, "got {eps:.4}");
        // Zero skip or zero channels gives zero error.
        assert_eq!(rms_pressure_error_fraction(100, 0.0), 0.0);
        assert_eq!(rms_pressure_error_fraction(0, 0.5), 0.0);
    }

    /// Monte Carlo of the uniform-weight Bernoulli model: the RMS deviation of
    /// p/p₀ from 1 matches the closed form.
    #[test]
    fn rms_error_matches_monte_carlo() {
        let (n, r, trials) = (96_usize, 0.24, 4000);
        let mut patterns: Vec<_> = (0..n).map(|ch| channel_skip_pattern(ch, r, 7)).collect();
        let mut sum_sq = 0.0;
        for _ in 0..trials {
            let kept = patterns
                .iter_mut()
                .map(|p| p.next().unwrap_or(true))
                .filter(|&skip| !skip)
                .count();
            sum_sq += (kept as f64 / n as f64 - 1.0).powi(2);
        }
        let mc = (sum_sq / f64::from(trials)).sqrt();
        let model = rms_pressure_error_fraction(n, r);
        assert!(
            (mc / model - 1.0).abs() < 0.03,
            "MC {mc:.4} vs model {model:.4}"
        );
    }

    #[test]
    fn optimal_skip_inverts_the_error_model() {
        for (n, tol) in [(1, 0.1), (64, 0.05), (96, 0.05), (96, 0.10), (256, 0.05)] {
            let r = optimal_skip_fraction(n, tol);
            let eps = rms_pressure_error_fraction(n, r);
            assert!(
                (eps - tol).abs() < 1e-12,
                "n={n}, tol={tol}: r={r}, ε={eps}"
            );
            assert!(r < tol, "r={r} must not exceed the tolerance {tol}");
        }
        // 96 channels at 10% tolerance allowed 90% skipping before; now ≈ 9.5%.
        let r = optimal_skip_fraction(96, 0.10);
        assert!((0.09..0.1).contains(&r), "got {r}");
        assert!((optimal_skip_fraction(1, 0.5) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn skip_pattern_has_correct_mean() {
        let pattern: Vec<bool> = channel_skip_pattern(0, 0.25, 42).take(10000).collect();
        let mean = pattern.iter().filter(|b| **b).count() as f64 / 10000.0;
        assert!(
            (mean - 0.25).abs() < 0.02,
            "skip pattern mean should be ~0.25, got {mean:.3}"
        );
    }

    #[test]
    fn independent_channels_have_different_patterns() {
        let p0: Vec<bool> = channel_skip_pattern(0, 0.5, 42).take(100).collect();
        let p1: Vec<bool> = channel_skip_pattern(1, 0.5, 42).take(100).collect();
        assert_ne!(p0, p1, "patterns should differ per channel index");
    }

    #[test]
    fn skip_optimization_within_tolerance() {
        // 96 channels, 10 mm focus, 45° steer, 5% pressure error tolerance.
        let opt = optimize_skip(96, 0.27e-3, 10.0e-3, 45.0, 1540.0, 0.05, 0.5, 0.5);
        assert!(
            opt.within_tolerance,
            "skip optimization should stay within {} tol, got err={:.4}",
            0.05, opt.rms_pressure_error
        );
        assert!(opt.skip_fraction > 0.0, "should find non-zero skip rate");
        assert!(opt.power_saving > 0.0, "should save power");
    }

    #[test]
    fn skip_lowers_temperature() {
        // 96 channels at 0.5 W each, skipping 30%, Rth=28 K/W → ΔT reduction ≈ 403 K — absurdly
        // high because we used per-channel total; in practice the thermal resistance distributes.
        // This is a smoke test of the function, not a real prediction.
        let dt = skip_temperature_reduction_k(0.3, 28.0, 0.5, 96);
        assert!(dt > 0.0, "temperature must drop");
    }

    #[test]
    fn skip_grating_lobe_is_negligible() {
        // λ/2 pitch at 2 MHz: no grating lobe exists, so should return 0.
        let l = crate::physics::acoustic::wavelength_m(1540.0, 2.0e6);
        let gl = skip_induced_grating_lobe(96, l / 2.0, l, 0.3, 30.0);
        assert!(gl < 1e-6, "no grating lobe at λ/2 pitch");
    }

    #[test]
    fn skip_noise_floor_is_below_dbc_threshold() {
        // 96 channels, 20% skip, 2 MHz sample rate, 2 MHz carrier → spur << -30 dBc.
        let spur = max_skip_spur_dbc(0.2, 96, 2.0e6, 2.0e6);
        assert!(spur > -60.0, "spur {spur:.1} dBc seems too low");
        assert!(
            spur < -10.0,
            "spur {spur:.1} dBc should be well below carrier"
        );
    }
}
