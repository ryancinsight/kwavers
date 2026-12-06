use super::*;
use eunomia::FloatElement;
use kwavers_core::constants::numerical::TWO_PI;
use leto::Array2;

/// Population standard deviation (ddof = 0) over all elements.
fn population_std(a: &Array2<f64>) -> f64 {
    let n = f64::from_count(a.size());
    let mean = a.iter().sum::<f64>() / n;
    (a.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n).sqrt()
}

#[test]
fn test_config_validation() {
    let config = IirFilterConfig::with_cutoff(0.1);
    config.validate().unwrap();

    let bad_cutoff_low = IirFilterConfig {
        cutoff_frequency: 0.0,
        ..Default::default()
    };
    assert!(bad_cutoff_low.validate().is_err());

    let bad_cutoff_high = IirFilterConfig {
        cutoff_frequency: 0.6,
        ..Default::default()
    };
    assert!(bad_cutoff_high.validate().is_err());

    let bad_order = IirFilterConfig {
        cutoff_frequency: 0.1,
        order: 0,
        zero_phase: false,
    };
    assert!(bad_order.validate().is_err());
}

#[test]
fn test_iir_filter_creation() {
    let config = IirFilterConfig::with_cutoff(0.05);
    let _filter = IirFilter::new(config).unwrap();
}

#[test]
fn test_filter_removes_dc_component() {
    // Use higher cutoff for more aggressive DC removal
    let config = IirFilterConfig::with_cutoff(0.05).with_zero_phase();
    let filter = IirFilter::new(config).unwrap();

    // Create signal with DC offset + oscillation
    let n_pixels = 5;
    let n_frames = 100;
    let mut data = Array2::<f64>::zeros((n_pixels, n_frames));

    for i in 0..n_pixels {
        for t in 0..n_frames {
            let dc = 10.0; // DC component (clutter)
            let ac = 2.0 * (TWO_PI * f64::from_count(t) / 20.0).sin();
            data[[i, t]] = dc + ac;
        }
    }

    let filtered = filter.filter(&data).unwrap();

    // Check that DC component is significantly reduced
    let original_mean = leto::mean_all(&data).unwrap();
    let filtered_mean = leto::mean_all(&filtered).unwrap();

    // Filtered mean should be much smaller than original
    assert!(filtered_mean.abs() < 0.3 * original_mean.abs());
}

#[test]
fn test_filter_preserves_high_frequency() {
    let config = IirFilterConfig::with_cutoff(0.05);
    let filter = IirFilter::new(config).unwrap();

    // Create high-frequency oscillation
    let n_pixels = 3;
    let n_frames = 100;
    let mut data = Array2::<f64>::zeros((n_pixels, n_frames));

    for i in 0..n_pixels {
        for t in 0..n_frames {
            // High-frequency signal (blood flow)
            data[[i, t]] = 3.0 * (TWO_PI * f64::from_count(t) / 5.0).sin();
        }
    }

    let filtered = filter.filter(&data).unwrap();

    // Check that high-frequency content is largely preserved
    let filtered_std = population_std(&filtered);
    let original_std = population_std(&data);

    assert!(filtered_std > 0.8 * original_std); // Should retain most amplitude
}

#[test]
fn test_zero_phase_filtering() {
    let config = IirFilterConfig::with_cutoff(0.1).with_zero_phase();
    let filter = IirFilter::new(config).unwrap();

    let n_frames = 50;
    let signal = Array2::from_shape_fn((1, n_frames), |[_, t]| {
        5.0 + 2.0 * (f64::from_count(t) * 0.4).sin()
    });

    // Zero-phase filtering should preserve signal shape better
    // (this is a weak test - full test would compare phase spectrum)
    let result = filter.filter(&signal).unwrap();
    assert_eq!(result.shape(), signal.shape());
}

#[test]
fn test_higher_order_filter() {
    let config = IirFilterConfig::with_cutoff(0.05).with_order(2);
    let filter = IirFilter::new(config).unwrap();

    let data = Array2::from_shape_fn((5, 100), |[_, t]| 10.0 + f64::from_count(t) * 0.1);

    let filtered = filter.filter(&data).unwrap();
    assert_eq!(filtered.shape(), data.shape());
}

#[test]
fn cutoff_and_nyquist_gain_hold_for_every_order_and_both_filter_modes() {
    let frames = 8192;
    let interior = 2000..6000;
    for order in 1..=4 {
        for cutoff in [0.01, 0.05, 0.2, 0.45] {
            for zero_phase in [false, true] {
                let config = IirFilterConfig {
                    cutoff_frequency: cutoff,
                    order,
                    zero_phase,
                };
                let filter = IirFilter::new(config).unwrap();
                let data = Array2::from_shape_fn([2, frames], |[row, t]| {
                    if row == 0 {
                        (TWO_PI * cutoff * f64::from_count(t)).sin()
                    } else if t.is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    }
                });
                let output = filter.filter(&data).unwrap();
                for (row, expected) in [(0, 0.5), (1, 1.0)] {
                    let power = |samples: &Array2<f64>| {
                        interior
                            .clone()
                            .map(|t| samples[[row, t]].powi(2))
                            .sum::<f64>()
                    };
                    let gain = power(&output) / power(&data);
                    assert!((gain - expected).abs() < 1e-7,
                        "order={order}, cutoff={cutoff}, zero_phase={zero_phase}, row={row}, power gain={gain}, expected={expected}");
                }
            }
        }
    }
}
