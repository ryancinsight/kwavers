//! Band-limit and gain-cap invariants of the backward absorption
//! compensation (#1841; Treeby, Zhang & Cox 2010, §3).

use super::{AbsorptionCompensation, BeyondBand, CompensationCutoff};
use kwavers_core::constants::DB_TO_NP;

/// 0.5 dB/(cm·MHz^1.1) in Np/(m·Hz^1.1).
fn alpha0_np() -> f64 {
    crate::absorption::power_law::power_law_db_cm_to_np_m_hz(0.5, 1.1)
}

#[test]
fn cutoff_from_max_gain_reaches_the_cap_over_the_grid() {
    let compensation = AbsorptionCompensation::default();
    let (alpha0, power, length) = (alpha0_np(), 1.1, 0.2);
    let cutoff = compensation.cutoff_hz(alpha0, power, length);
    let gain_db = alpha0 * cutoff.powf(power) * length / DB_TO_NP;
    assert!(
        (gain_db - AbsorptionCompensation::DEFAULT_MAX_GAIN_DB).abs() < 1e-9,
        "cutoff {cutoff} Hz gives {gain_db} dB"
    );
    assert!(compensation.cutoff_hz(0.0, power, length).is_infinite());
}

#[test]
fn weight_is_exact_in_band_and_never_positive_beyond() {
    let cutoff = 2.0e6;
    let unity = AbsorptionCompensation {
        cutoff: CompensationCutoff::FrequencyHz(cutoff),
        ..AbsorptionCompensation::default()
    };
    let attenuate = AbsorptionCompensation {
        beyond_band: BeyondBand::Attenuate,
        ..unity
    };
    // Flat band ends at (1 − r)·f_c = 1 MHz.
    for f in [0.0, 0.5e6, 1.0e6] {
        assert_eq!(unity.weight(f, cutoff), 1.0);
        assert_eq!(attenuate.weight(f, cutoff), 1.0);
    }
    // Midway through the taper the Tukey window is 0.5.
    assert!((unity.weight(1.5e6, cutoff) - 0.5).abs() < 1e-12);
    assert!(attenuate.weight(1.5e6, cutoff).abs() < 1e-12);
    for f in [2.0e6, 3.0e6, 1.0e9] {
        assert_eq!(unity.weight(f, cutoff), 0.0);
        assert_eq!(attenuate.weight(f, cutoff), -1.0);
    }
}

#[test]
fn validate_rejects_out_of_range_parameters() {
    let valid = AbsorptionCompensation::default();
    assert!(valid.validate().is_ok());
    for bad in [
        AbsorptionCompensation {
            taper_ratio: 1.5,
            ..valid
        },
        AbsorptionCompensation {
            cutoff: CompensationCutoff::FrequencyHz(0.0),
            ..valid
        },
        AbsorptionCompensation {
            cutoff: CompensationCutoff::MaxGainDb(f64::NAN),
            ..valid
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn hard_cut_is_zero_on_the_cutoff_bin() {
    let cutoff = 2.0e6;
    let hard = AbsorptionCompensation {
        cutoff: CompensationCutoff::FrequencyHz(cutoff),
        taper_ratio: 0.0,
        ..AbsorptionCompensation::default()
    };
    assert_eq!(hard.weight(1.999_999e6, cutoff), 1.0);
    assert_eq!(hard.weight(cutoff, cutoff), 0.0);
}

/// The rate clamp is the gain budget per march: `G·ln(10)/20 / L` for a dB
/// cap, none for an explicit cutoff frequency or an empty path.
#[test]
fn rate_is_clamped_at_the_per_march_budget() {
    let compensation = AbsorptionCompensation::default();
    let length = 0.2;
    let cap = compensation.rate_cap(length);
    let budget_db = cap * length / DB_TO_NP;
    assert!((budget_db - AbsorptionCompensation::DEFAULT_MAX_GAIN_DB).abs() < 1e-12);
    // Flat absorption (y = 0): no band limit, but the rate stops at the cap.
    let cutoff = compensation.cutoff_hz(40.0, 0.0, length);
    assert!(cutoff.is_infinite());
    assert_eq!(compensation.rate(5.0e6, 40.0, cutoff, length), cap);
    assert_eq!(compensation.rate(5.0e6, 1.0, cutoff, length), 1.0);
    assert!(compensation.rate_cap(0.0).is_infinite());
    let explicit = AbsorptionCompensation {
        cutoff: CompensationCutoff::FrequencyHz(1.0e6),
        ..compensation
    };
    assert!(explicit.rate_cap(length).is_infinite());
}

/// `Zero` keeps Unity's in-band gain and adds the per-march low-pass
/// `ln W(f) / L`: unchanged in the flat band, `ln(0.5)/L` mid-taper, and a
/// zero mask (`-∞`) at and above the cutoff.
#[test]
fn zero_beyond_band_spreads_the_low_pass_over_the_march() {
    let (cutoff, length, alpha) = (2.0e6, 0.2, 3.0);
    let unity = AbsorptionCompensation {
        cutoff: CompensationCutoff::FrequencyHz(cutoff),
        ..AbsorptionCompensation::default()
    };
    let zero = AbsorptionCompensation {
        beyond_band: BeyondBand::Zero,
        ..unity
    };
    for f in [0.0, 0.5e6, 1.0e6] {
        assert_eq!(
            zero.rate(f, alpha, cutoff, length),
            unity.rate(f, alpha, cutoff, length)
        );
    }
    let mid = zero.rate(1.5e6, alpha, cutoff, length);
    let expected = unity.rate(1.5e6, alpha, cutoff, length) + 0.5f64.ln() / length;
    assert!((mid - expected).abs() < 1e-12, "{mid} vs {expected}");
    // A whole march multiplies the mid-taper bin by exp(0.5·α·L)·0.5.
    let whole = (mid * length).exp();
    assert!((whole - (0.5 * alpha * length).exp() * 0.5).abs() < 1e-12);
    for f in [2.0e6, 3.0e6] {
        let rate = zero.rate(f, alpha, cutoff, length);
        assert_eq!(rate, f64::NEG_INFINITY);
        assert_eq!((rate * 1.0e-4).exp(), 0.0);
    }
    assert_eq!(zero.weight(1.5e6, cutoff), unity.weight(1.5e6, cutoff));
}
