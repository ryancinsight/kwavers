//! Gain-cap invariant of the KZK backward sub-step gains (#1841; Treeby,
//! Zhang & Cox 2010, §3).

use super::BackwardGain;
use crate::forward::nonlinear::kzk::spectral_helpers::power_law_bin_rates;
use crate::forward::nonlinear::kzk::{AbsorptionCompensation, BeyondBand};
use kwavers_core::constants::DB_TO_NP;

/// 0.5 dB/(cm·MHz^1.1) in Np/(m·Hz^1.1).
fn alpha0_np() -> f64 {
    kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m_hz(0.5, 1.1)
}

/// Long-path Nyquist-noise case: 40 cm of 0.5 dB/(cm·MHz^1.1) with a 32 MHz
/// Nyquist bin. The unlimited inverse gain at Nyquist would be
/// exp(+α(f_Nyq)·L) ≈ 10^41; the default band limit must hold every bin's
/// cumulative gain over the grid to at most 40 dB.
#[test]
fn cumulative_gain_never_exceeds_the_cap() {
    let (nt, dt, dz, nz, power) = (512, 1.0 / 64.0e6, 0.5e-3, 800, 1.1);
    let alpha0 = alpha0_np();
    let unlimited_nyquist_db = alpha0 * 32.0e6_f64.powf(power) * nz as f64 * dz / DB_TO_NP;
    assert!(unlimited_nyquist_db > 400.0, "{unlimited_nyquist_db}");

    let cap = 10f64.powf(AbsorptionCompensation::DEFAULT_MAX_GAIN_DB / 20.0);
    for beyond_band in [BeyondBand::Unity, BeyondBand::Attenuate, BeyondBand::Zero] {
        let compensation = AbsorptionCompensation {
            beyond_band,
            ..AbsorptionCompensation::default()
        };
        let rates = power_law_bin_rates(alpha0, power, nt, dt);
        let gain = BackwardGain::new(&compensation, &rates, alpha0, power, dt, dz, nz);
        let df = 1.0 / (nt as f64 * dt);
        for (k, (&half, &full)) in gain.half.iter().zip(&gain.full).enumerate() {
            let cumulative = half.powi(2 * nz as i32);
            assert!(cumulative <= cap * (1.0 + 1e-9), "bin {k}: {cumulative}");
            assert!((half * half - full).abs() <= 1e-12 * full, "bin {k}");
            let pos_k = if k <= nt / 2 { k } else { nt - k };
            if pos_k as f64 * df >= gain.cutoff_hz {
                assert!(half <= 1.0, "bin {k} above f_c amplified: {half}");
                if beyond_band == BeyondBand::Zero {
                    assert_eq!(half, 0.0, "bin {k} above f_c not removed");
                }
            }
        }
    }
}

/// Frequency-flat (`y = 0`) and decreasing (`y < 0`) absorption: the cutoff
/// imposes no band limit (`f_c = ∞`), so before the per-bin rate clamp every
/// bin gained the uncapped `exp(α·L)` (≈ 70 dB here for `y = 0`). The clamp
/// at `G·ln(10)/20 / L` must hold every bin within the 40 dB cap.
#[test]
fn cap_holds_for_flat_and_decreasing_absorption() {
    let (nt, dt, dz, nz) = (256, 1.0 / 64.0e6, 0.5e-3, 400);
    let cap = 10f64.powf(AbsorptionCompensation::DEFAULT_MAX_GAIN_DB / 20.0);
    for power in [0.0, -0.5] {
        // 0.04 Np/m·Hz^-y at y = 0 → 8 Np = 69.5 dB over L = 0.2 m.
        let alpha0 = 40.0 * 1.0e6_f64.powf(-power);
        let compensation = AbsorptionCompensation::default();
        let rates = power_law_bin_rates(alpha0, power, nt, dt);
        assert!(rates[1] * nz as f64 * dz / DB_TO_NP > 60.0, "y = {power}");
        let gain = BackwardGain::new(&compensation, &rates, alpha0, power, dt, dz, nz);
        assert!(gain.cutoff_hz.is_infinite());
        for (k, &half) in gain.half.iter().enumerate() {
            let cumulative = half.powi(2 * nz as i32);
            assert!(
                cumulative <= cap * (1.0 + 1e-9),
                "y = {power}, bin {k}: {cumulative}"
            );
        }
    }
}
