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
