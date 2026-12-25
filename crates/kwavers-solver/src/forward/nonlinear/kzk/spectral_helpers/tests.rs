//! The shared per-bin power-law rates reproduce, bit for bit, the per-bin
//! loops they replaced in the KZK and cylindrical-KZK absorption operators.

use super::{attenuation_mask, folded_frequency_hz, folded_omega, power_law_bin_rates};
use kwavers_core::constants::numerical::TWO_PI;

/// The loop formerly inlined in `KzkAbsorptionOperator::build_mask` and
/// `CylindricalAbsorption::build_mask` (verbatim copies).
fn legacy_mask(alpha0_np: f64, power: f64, nt: usize, dt: f64, step_size: f64) -> Vec<f64> {
    let df = 1.0 / (nt as f64 * dt);
    let mut mask = vec![1.0_f64; nt];
    for (k, elem) in mask.iter_mut().enumerate().skip(1) {
        let pos_k = if k <= nt / 2 { k } else { nt - k };
        let freq_hz = pos_k as f64 * df;
        let alpha = alpha0_np * freq_hz.powf(power);
        *elem = (-alpha * step_size).exp();
    }
    mask
}

#[test]
fn shared_rates_reproduce_the_legacy_masks_bit_for_bit() {
    for (nt, dt) in [(512, 1.0 / 64.0e6), (1000, 10.0e-9), (257, 3.3e-8)] {
        for power in [0.5, 1.1, 2.0] {
            let alpha0 =
                kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m_hz(0.7, power);
            let rates = power_law_bin_rates(alpha0, power, nt, dt);
            for step in [0.25e-3, 0.5e-3, 1.0e-3, 0.0] {
                let shared = attenuation_mask(&rates, step);
                let legacy = legacy_mask(alpha0, power, nt, dt, step);
                let same = shared
                    .iter()
                    .zip(&legacy)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "nt={nt} y={power} dz={step}");
            }
        }
    }
}

#[test]
fn folded_frequency_matches_the_angular_fold() {
    let (nt, dt) = (1000, 10.0e-9);
    for k in 0..nt {
        let pos_k = if k <= nt / 2 { k } else { nt - k };
        let legacy_omega = pos_k as f64 * (TWO_PI / (nt as f64 * dt));
        assert_eq!(folded_omega(k, nt, dt).to_bits(), legacy_omega.to_bits());
        let hz = folded_frequency_hz(k, nt, dt);
        assert!((hz * TWO_PI - legacy_omega).abs() <= 1e-9 * legacy_omega.max(1.0));
    }
    assert_eq!(power_law_bin_rates(1.0, -1.0, nt, dt)[0], 0.0);
}
