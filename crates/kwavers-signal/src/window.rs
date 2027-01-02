use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::ApodizationType;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignalWindowType {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
    Gaussian,
    Tukey { alpha: f64 },
}

impl From<SignalWindowType> for ApodizationType {
    fn from(window: SignalWindowType) -> Self {
        match window {
            SignalWindowType::Rectangular => Self::Uniform,
            SignalWindowType::Hann => Self::Hanning,
            SignalWindowType::Hamming => Self::Hamming,
            SignalWindowType::Blackman => Self::Blackman,
            SignalWindowType::Gaussian => Self::Gaussian { sigma: 0.4 },
            SignalWindowType::Tukey { alpha } => Self::Tukey { r: alpha },
        }
    }
}

#[must_use]
pub fn window_value(window: SignalWindowType, normalized_time: f64) -> f64 {
    if !(0.0..=1.0).contains(&normalized_time) {
        return 0.0;
    }

    ApodizationType::from(window).linear_weight(normalized_time)
}

/// Apodization weight of a symmetric window at a normalized frequency
/// magnitude `ν = |f| / f_cut`.
///
/// Returns the right half of the window evaluated at `½(1 + |ν|)`: unity at
/// DC (`ν = 0`), the window edge value at the cutoff (`|ν| = 1`; 0 for Hann,
/// 0.08 for Hamming) and zero beyond it. The weight depends on `|ν|` only, so
/// positive and negative frequency bins receive identical gain. This is the
/// form used to apodize the ramp of filtered back-projection,
/// `H(f) = |f|/f_N · w(|f|/f_N)` (Kak & Slaney 1988, ch. 3, Eq. 43).
#[must_use]
pub fn apodization_value(window: SignalWindowType, normalized_frequency: f64) -> f64 {
    let nu = normalized_frequency.abs();
    if nu > 1.0 || nu.is_nan() {
        return 0.0;
    }
    window_value(window, 0.5f64.mul_add(nu, 0.5))
}

/// Get win.
#[must_use]
pub fn get_win(window: SignalWindowType, n: usize, symmetric: bool) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }

    let kind = ApodizationType::from(window);
    // Only Tukey has parameter-dependent endpoint branches. Preserve
    // its direct evaluation at each position, even for subnormal alpha.
    let span = if symmetric { n - 1 } else { n };
    if let ApodizationType::Tukey { r } = kind {
        return (0..n)
            .map(|i| kwavers_math::tukey(i as f64 / span as f64, r))
            .collect();
    }
    if kind == ApodizationType::Uniform {
        return vec![1.0; n];
    }
    // Mirror around span/2. A periodic window omits the final copy of
    // sample zero. Right-half coefficients may differ by roundoff.
    let mut values = Vec::with_capacity(n);
    values.extend((0..=span / 2).map(|i| kind.linear_weight(i as f64 / span as f64)));
    for i in values.len()..n {
        values.push(values[span - i]);
    }
    values
}
/// Apply window.
/// # Errors
/// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
///
pub fn apply_window(signal: &[f64], window: &[f64]) -> KwaversResult<Vec<f64>> {
    if signal.len() != window.len() {
        return Err(KwaversError::InvalidInput(format!(
            "window length mismatch: signal has {}, window has {}",
            signal.len(),
            window.len()
        )));
    }

    Ok(signal
        .iter()
        .zip(window.iter())
        .map(|(&x, &w)| x * w)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn apodization_peaks_at_dc_and_reaches_window_edge_at_cutoff() {
        for (window, edge) in [
            (SignalWindowType::Hann, 0.0),
            (SignalWindowType::Hamming, 0.08),
            (SignalWindowType::Rectangular, 1.0),
        ] {
            assert!((apodization_value(window, 0.0) - 1.0).abs() < 1e-12);
            assert!((apodization_value(window, 1.0) - edge).abs() < 1e-12);
            assert!((apodization_value(window, -1.0) - edge).abs() < 1e-12);
            assert_eq!(apodization_value(window, 1.5), 0.0);
            for nu in [0.1, 0.4, 0.75] {
                assert_eq!(
                    apodization_value(window, nu),
                    apodization_value(window, -nu)
                );
            }
        }
        // Hann half-window: 0.5 (1 + cos(pi nu)).
        let nu = 0.3_f64;
        let expected = 0.5 * (1.0 + (std::f64::consts::PI * nu).cos());
        assert!((apodization_value(SignalWindowType::Hann, nu) - expected).abs() < 1e-12);
    }

    #[test]
    fn hann_symmetric_has_zero_endpoints() {
        let w = get_win(SignalWindowType::Hann, 8, true);
        assert_eq!(w.len(), 8);
        assert!((w[0] - 0.0).abs() < 1e-12);
        assert!((w[7] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn hann_periodic_does_not_repeat_endpoint() {
        let w = get_win(SignalWindowType::Hann, 8, false);
        assert_eq!(w.len(), 8);
        assert!((w[0] - 0.0).abs() < 1e-12);
        assert!(w[7] > 0.0);
    }

    #[test]
    fn apply_window_rejects_mismatched_lengths() {
        let err = apply_window(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert!(err.to_string().contains("window length mismatch"));
    }

    proptest! {
        #[test]
        fn get_win_returns_expected_length(n in 0usize..256) {
            let w = get_win(SignalWindowType::Hann, n, true);
            prop_assert_eq!(w.len(), n);
        }

        #[test]
        fn window_value_is_zero_outside_unit_interval(x in any::<f64>()) {
            prop_assume!(x.is_finite());
            prop_assume!(!(0.0..=1.0).contains(&x));
            let y = window_value(SignalWindowType::Hann, x);
            prop_assert_eq!(y, 0.0);
        }
    }

    #[test]
    fn symmetric_and_periodic_indices_include_even_and_odd_tails() {
        use SignalWindowType as W;
        for window in [
            W::Rectangular,
            W::Hann,
            W::Hamming,
            W::Blackman,
            W::Gaussian,
            W::Tukey { alpha: 0.35 },
            W::Tukey {
                alpha: f64::from_bits(1),
            },
        ] {
            for n in [2, 3, 8, 9, 127, 1024] {
                for symmetric in [true, false] {
                    let span = if symmetric { n - 1 } else { n };
                    let values = get_win(window, n, symmetric);
                    assert_eq!(values.len(), n);
                    for (i, w) in values.iter().enumerate() {
                        assert!((w - window_value(window, i as f64 / span as f64)).abs() < 2e-15);
                    }
                }
            }
        }
    }

    #[test]
    fn gaussian_keeps_full_span_in_time_and_frequency() {
        // scipy.signal.windows.gaussian(5, std=1.6)
        let expected = [
            0.45783336177161427,
            0.8225775623986646,
            1.,
            0.8225775623986646,
            0.45783336177161427,
        ];
        let g = SignalWindowType::Gaussian;
        for (n, symmetric) in [(5, true), (4, false)] {
            for (actual, reference) in get_win(g, n, symmetric).iter().zip(expected) {
                assert!((actual - reference).abs() < 1e-14);
            }
        }
        assert!((apodization_value(g, -0.5) - expected[1]).abs() < 1e-14);
        assert_eq!(window_value(g, f64::NAN), 0.);
        assert_eq!(get_win(g, 1, false), [1.]);
        assert_eq!(
            get_win(SignalWindowType::Tukey { alpha: 0.5 }, 5, true),
            [0., 1., 1., 1., 0.]
        );
    }
}
