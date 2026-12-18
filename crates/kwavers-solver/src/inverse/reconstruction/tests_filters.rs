//! Reference responses: Kak & Slaney (1988) ch. 3, Eq. 43 and Table 3.1, with
//! `ν = |f| / f_N` and the window a function of `|f|` peaked at DC.

use super::*;
use std::f64::consts::PI;

fn expected(filter: &ReconstructionFilterType, nu: f64) -> f64 {
    match filter {
        ReconstructionFilterType::None => 1.0,
        ReconstructionFilterType::RamLak => nu,
        ReconstructionFilterType::SheppLogan => (2.0 / PI) * (PI * nu / 2.0).sin(),
        ReconstructionFilterType::Cosine => nu * (PI * nu / 2.0).cos(),
        ReconstructionFilterType::Hamming => nu * (0.54 + 0.46 * (PI * nu).cos()),
        ReconstructionFilterType::Hann => nu * 0.5 * (1.0 + (PI * nu).cos()),
    }
}

const ALL: [ReconstructionFilterType; 6] = [
    ReconstructionFilterType::None,
    ReconstructionFilterType::RamLak,
    ReconstructionFilterType::SheppLogan,
    ReconstructionFilterType::Cosine,
    ReconstructionFilterType::Hamming,
    ReconstructionFilterType::Hann,
];

#[test]
fn ramp_family_is_symmetric_and_apodized_toward_nyquist() {
    let n = 128;
    for filter in &ALL {
        for i in 1..n {
            assert_eq!(filter.bin_response(i, n), filter.bin_response(n - i, n));
            let nu = 2.0 * i.min(n - i) as f64 / n as f64;
            assert!((filter.bin_response(i, n) - expected(filter, nu)).abs() < 1e-12);
        }
    }
    for filter in [
        ReconstructionFilterType::Hamming,
        ReconstructionFilterType::Hann,
    ] {
        assert_eq!(filter.bin_response(0, n), 0.0);
        // Low frequencies keep the ramp, Nyquist reaches the window edge.
        let low = filter.bin_response(1, n) / ReconstructionFilterType::RamLak.bin_response(1, n);
        assert!(low > 0.999, "{filter:?} low-frequency gain {low}");
    }
    assert!(ReconstructionFilterType::Hann.bin_response(n / 2, n).abs() < 1e-12);
    assert!((ReconstructionFilterType::Hamming.bin_response(n / 2, n) - 0.08).abs() < 1e-12);
}

#[test]
fn apodized_ramp_passes_less_high_frequency_energy_than_ram_lak() {
    let n = 128;
    let fraction = |filter: &ReconstructionFilterType| {
        let gains = (0..n).map(|i| filter.bin_response(i, n).powi(2));
        let total: f64 = gains.clone().sum();
        let high: f64 = gains
            .enumerate()
            .filter(|(i, _)| 2 * (*i).min(n - i) > n / 2)
            .map(|(_, g)| g)
            .sum();
        high / total
    };
    let ram_lak = fraction(&ReconstructionFilterType::RamLak);
    for filter in [
        ReconstructionFilterType::Hamming,
        ReconstructionFilterType::Hann,
    ] {
        assert!(fraction(&filter) < ram_lak, "{filter:?}");
    }
}

/// A sinusoid at bin `k` is an eigenvector of every filter, so filtering must
/// scale it by `H(2k/n)` along the time axis, whichever axis that is. A taper
/// of the time samples (the old Hann/Hamming route) does not.
#[test]
fn filters_scale_sinusoids_along_the_time_axis() {
    let (n, k, traces) = (64, 8, 3);
    let wave = |i: usize| (2.0 * PI * (k * i) as f64 / n as f64).cos();
    let sensor_time = Array2::from_shape_fn([traces, n], |[s, i]| (s + 1) as f64 * wave(i));
    let time_sensor = Array2::from_shape_fn([n, traces], |[i, s]| (s + 1) as f64 * wave(i));
    for filter in &ALL {
        let gain = expected(filter, 2.0 * k as f64 / n as f64);
        let a = apply_reconstruction_filter(&sensor_time, filter, 1.0e6).unwrap();
        let b = filter_traces(time_sensor.view(), filter, 0, 1.0e6).unwrap();
        for s in 0..traces {
            for i in 0..n {
                let want = gain * (s + 1) as f64 * wave(i);
                assert!((a[[s, i]] - want).abs() < 1e-10, "{filter:?}");
                assert!((b[[i, s]] - want).abs() < 1e-10, "{filter:?}");
            }
        }
    }
    assert!(filter_traces(time_sensor.view(), &ALL[1], 2, 1.0).is_err());
}
