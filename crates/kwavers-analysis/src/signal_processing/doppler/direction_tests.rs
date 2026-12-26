//! Physical oracles use signed bin numbers and distance travelled per pulse.
use super::*;
use crate::signal_processing::baseband::{demodulate_rf_to_iq, IqDemodulationConfig};
use aequitas::systems::si::quantities::{Angle, Frequency};
use eunomia::Complex64;
use leto::{Array1, Array2, Array3};
use std::f64::consts::{FRAC_PI_2, TAU};

fn config(n: usize) -> ColorFlowConfig {
    ColorFlowConfig {
        autocorrelation: AutocorrelationConfig {
            prf: Frequency::from_base(5000.),
            ensemble_size: n,
            ..Default::default()
        },
        wall_filter: WallFilterConfig {
            filter_type: WallFilterType::HighPass,
        },
        spatial_averaging: None,
    }
}

fn compare(iq: &Array1<Complex64>, expected: f64) {
    let n = iq.len();
    let volume = Array3::from_shape_fn([n, 1, 1], |[i, _, _]| iq[i]);
    let color = ColorFlowImaging::new(config(n))
        .process(&volume.view())
        .unwrap();
    let sample = color.velocity_at(0, 0).unwrap();
    assert!((sample.velocity.into_base() - expected).abs() < 1e-10);
    assert_eq!(
        sample.direction,
        if expected > 0. {
            FlowDirection::Toward
        } else {
            FlowDirection::Away
        }
    );
    let pw = PulsedWaveDoppler::new(PWDConfig {
        fft_size: n,
        prf: Frequency::from_base(5000.),
        ..Default::default()
    });
    let s = pw.signed_spectrum(iq.view()).unwrap();
    let peak = (0..n)
        .max_by(|&a, &b| s.power[a].total_cmp(&s.power[b]))
        .unwrap();
    assert!((s.velocity_m_s[peak] - expected).abs() < 1e-12);
}

#[test]
fn rf_delay_progression_and_wrapping() {
    // 154 micrometres is half a wavelength. One cycle/pulse is 0.77 m/s.
    for (bin, wrapped) in [(8, 8), (-8, -8), (31, 31), (-31, -31), (36, -28), (-36, 28)] {
        let rf = Array2::from_shape_fn([64, 32], |[pulse, i]| {
            let range_change = -(bin as f64) * 154e-6 * pulse as f64 / 64.;
            (TAU * 5e6 * (i as f64 / 20e6 - 2. * range_change / 1540.)).cos()
        });
        let iq = demodulate_rf_to_iq(
            rf.view(),
            IqDemodulationConfig::from_frequencies(
                Frequency::from_base(20e6),
                Frequency::from_base(5e6),
            )
            .unwrap(),
        )
        .unwrap();
        compare(
            &Array1::from_shape_fn([64], |[i]| iq[[i, 7]]),
            0.77 * wrapped as f64 / 64.,
        );
    }
    compare(
        &Array1::from_shape_fn([64], |[i]| {
            Complex64::new(if i % 2 == 0 { 1. } else { -1. }, 0.)
        }),
        -0.385,
    );
}

#[test]
fn off_bin_phase_and_cw_actual_rate() {
    for sign in [-1., 1.] {
        let iq = Array3::from_shape_fn([16, 1, 1], |[i, _, _]| {
            let p = sign * 0.2 * i as f64;
            Complex64::new(p.cos(), p.sin())
        });
        let (v, _) = AutocorrelationEstimator::new(config(16).autocorrelation)
            .estimate(&iq.view())
            .unwrap();
        assert!((v[[0, 0]] - sign * 0.024509861236151887).abs() < 1e-13);
        // fs / round(fs / 99.9 kHz) = 100 kHz. Eight bins at N=256.
        let mut c = CwDopplerConfig::new(
            Frequency::from_base(5e6),
            Frequency::from_base(20e6),
            Angle::from_base(0.),
        );
        c.baseband_rate = Frequency::from_base(99900.);
        let rf: Vec<_> = (0..51200)
            .map(|i| (TAU * (5e6 + sign * 3125.) * f64::from(i) / 20e6).cos())
            .collect();
        let s = ContinuousWaveDoppler::new(c).spectrum(&rf).unwrap();
        assert!((s.peak_velocity().into_base() - sign * 0.48125).abs() < 1e-12);
    }
}

#[test]
fn shared_geometry_and_wall_clock() {
    let right = Angle::from_base(FRAC_PI_2);
    let mut c = config(8);
    c.autocorrelation.beam_angle = right;
    let iq = Array3::from_shape_fn([8, 1, 1], |_| Complex64::new(1., 0.));
    assert!(ColorFlowImaging::new(c).process(&iq.view()).is_err());
    assert!(PulsedWaveDoppler::new(PWDConfig {
        beam_angle: right,
        ..Default::default()
    })
    .max_velocity()
    .is_err());
    assert!(
        CwDopplerConfig::new(Frequency::from_base(5e6), Frequency::from_base(20e6), right)
            .velocity_from_frequency(Frequency::from_base(100.))
            .is_err()
    );
    let mut c = config(8);
    c.wall_filter.filter_type = WallFilterType::IIR {
        cutoff_frequency: Frequency::from_base(2500.),
    };
    assert!(ColorFlowImaging::new(c.clone())
        .process(&iq.view())
        .is_err());
    c.autocorrelation.prf = Frequency::from_base(10000.);
    assert!(ColorFlowImaging::new(c).process(&iq.view()).is_ok());
    assert_eq!(AutocorrelationConfig::cardiac().prf.into_base(), 4000.);
}

// Analytic projected velocities, sampled at whole FFT bins so wall DC
// subtraction has no leakage. These are signal phantoms, not CFD solutions.
fn flow_maps(split: bool) -> Vec<[f64; 3]> {
    const N: usize = 64;
    let bin = |row: usize, col: usize| {
        let x = col as f64 / 127.;
        let y = (row as f64 - 31.5) / 32.;
        let (radial, peak) = if split {
            // Opposite axial projections downstream of a symmetric fork.
            let offset = ((x - 0.34).max(0.) * 0.96).min(0.55);
            let width = 0.29 - 0.1 * (offset / 0.55);
            (
                (y.abs() - offset) / width,
                if x < 0.34 { 12. } else { -22. * y.signum() },
            )
        } else {
            // Planar continuity. The narrowest section exceeds Nyquist.
            let width = 0.57 - 0.41 * (-((x - 0.5) / 0.15).powi(2)).exp();
            (y / width, 12. * 0.57 / width)
        };
        (peak * (1. - radial * radial).max(0.)).round() as i32
    };
    let tone = |n: usize, k: i32| {
        let p = TAU * f64::from(k) * n as f64 / N as f64;
        Complex64::new(p.cos(), p.sin())
    };
    let iq = Array3::from_shape_fn([N, 64, 128], |[n, r, c]| tone(n, bin(r, c)));
    let result = ColorFlowImaging::new(config(N))
        .process(&iq.view())
        .unwrap();
    let pw = PulsedWaveDoppler::new(PWDConfig {
        fft_size: N,
        prf: Frequency::from_base(5000.),
        ..Default::default()
    });
    let mut peaks = std::collections::BTreeMap::new();
    let mut samples = Vec::new();
    for r in 0..64 {
        for c in 0..128 {
            let k = bin(r, c);
            let physical = f64::from(k) * 0.77 / 64.;
            let expected = f64::from((k + 32).rem_euclid(64) - 32) * 0.77 / 64.;
            let color = result.velocity.metres_per_second()[[r, c]];
            assert!((color - expected).abs() < 1e-11, "bin {k}, got {color}");
            let spectral = *peaks.entry(k).or_insert_with(|| {
                let line = Array1::from_shape_fn([N], |[n]| iq[[n, r, c]]);
                let s = pw.signed_spectrum(line.view()).unwrap();
                let i = (0..N)
                    .max_by(|&a, &b| s.power[a].total_cmp(&s.power[b]))
                    .unwrap();
                if k == 0 {
                    assert!(s.power[i] < 1e-20);
                    0.
                } else {
                    s.velocity_m_s[i]
                }
            });
            assert!((spectral - expected).abs() < 1e-11);
            samples.push([physical, color, spectral]);
        }
    }
    samples
}

#[test]
fn venturi_and_bifurcation() {
    let jet = flow_maps(false);
    assert!(jet.iter().any(|v| v[0] > 0.385 && v[1] < 0.));
    let fork = flow_maps(true);
    assert!(fork[16 * 128 + 120][1] > 0. && fork[47 * 128 + 120][1] < 0.);
}

#[test]
fn odd_cw_record_centres_dc() {
    let cfg = CwDopplerConfig::new(
        Frequency::from_base(5e6),
        Frequency::from_base(20e6),
        Angle::from_base(0.),
    );
    let rf: Vec<_> = (0..63 * 200)
        .map(|i| (TAU * f64::from(i) / 4.).cos())
        .collect();
    let s = ContinuousWaveDoppler::new(cfg).spectrum(&rf).unwrap();
    assert_eq!(s.peak_velocity().into_base(), 0.);
}

#[test]
fn off_bin_signed_spectrum_and_colour_agree_within_half_bin() {
    // Finite record, deliberately off the FFT grid. The two filters
    // remove DC differently, so only the raw lag estimator is exact.
    for sign in [-1., 1.] {
        let n = 256;
        let iq = Array1::from_shape_fn([n], |[i]| {
            let phase = sign * 0.2 * i as f64;
            Complex64::new(phase.cos(), phase.sin())
        });
        let volume = Array3::from_shape_fn([n, 1, 1], |[i, _, _]| iq[i]);
        let color = ColorFlowImaging::new(config(n))
            .process(&volume.view())
            .unwrap();
        let pw = PulsedWaveDoppler::new(PWDConfig {
            fft_size: n,
            prf: Frequency::from_base(5000.),
            ..Default::default()
        });
        let s = pw.signed_spectrum(iq.view()).unwrap();
        let peak = (0..n)
            .max_by(|&a, &b| s.power[a].total_cmp(&s.power[b]))
            .unwrap();
        let expected = sign * 0.024509861236151887;
        let half_bin = 0.77 / 512.;
        for v in [
            color.velocity.at(0, 0).unwrap().into_base(),
            s.velocity_m_s[peak],
        ] {
            assert!((v - expected).abs() < half_bin);
        }
    }
}

#[test]
fn obtuse_axis_preserves_axial_direction() {
    let mut c = config(16);
    c.autocorrelation.beam_angle = Angle::from_base(TAU / 3.);
    let iq = Array3::from_shape_fn([16, 1, 1], |[i, _, _]| {
        let phase = TAU * i as f64 / 8.;
        Complex64::new(phase.cos(), phase.sin())
    });
    let result = ColorFlowImaging::new(c).process(&iq.view()).unwrap();
    let sample = result.velocity_at(0, 0).unwrap();
    assert!((sample.velocity.into_base() + 0.1925).abs() < 1e-12);
    assert_eq!(sample.direction, FlowDirection::Toward);
}
