//! Independent coefficient, wire-format and far-field regressions.
use super::{create_apodization_weights as weights, Beamforming3dApodizationWindow as W};
use kwavers_math::ApodizationType as A;

#[test]
fn serialized_window_fixtures_round_trip() {
    for (json, expected) in [
        (r#""Uniform""#, A::Uniform),
        (r#""Hanning""#, A::Hanning),
        (r#""Hamming""#, A::Hamming),
        (r#""Blackman""#, A::Blackman),
        (
            r#"{"Gaussian":{"sigma":0.25}}"#,
            A::Gaussian { sigma: 0.25 },
        ),
        (r#"{"Tukey":{"r":0.5}}"#, A::Tukey { r: 0.5 }),
        (r#"{"Kaiser":{"beta":8.6}}"#, A::Kaiser { beta: 8.6 }),
    ] {
        assert_eq!(serde_json::from_str::<A>(json).unwrap(), expected);
        assert_eq!(serde_json::to_string(&expected).unwrap(), json);
    }
}

#[test]
fn custom_prefix_order_padding_and_surplus() {
    for len in [0, 5, 12, 13] {
        let values: Vec<_> = (0..len).map(|i| f64::from(i) - 2.5).collect();
        let mask = weights((2, 3, 2), &W::Custom(values.clone()));
        for i in 0..12 {
            assert_eq!(
                mask[[i / 6, i / 2 % 3, i % 2]],
                values.get(i).copied().unwrap_or(1.) as f32
            );
        }
    }
}

#[test]
fn radial_oracle_all_octants_and_clipped_corners() {
    for shape in [
        (0, 3, 1),
        (4, 0, 2),
        (2, 1, 0),
        (1, 1, 1),
        (1, 7, 8),
        (4, 6, 10),
        (9, 7, 5),
        (17, 1, 1),
    ] {
        let (nx, ny, nz) = shape;
        for window in [
            W::Hann,
            W::Hamming,
            W::Blackman,
            W::Gaussian { sigma: 0.4 },
            W::Gaussian { sigma: 0. },
        ] {
            let mask = weights(shape, &window);
            assert_eq!(mask.shape(), [nx, ny, nz]);
            let offset = |i: usize, n: usize| {
                (2 * i).abs_diff(n - 1) as f64 / n.saturating_sub(1).max(1) as f64
            };
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let r = offset(i, nx)
                            .hypot(offset(j, ny))
                            .hypot(offset(k, nz))
                            .min(1.);
                        let c2 = (std::f64::consts::FRAC_PI_2 * r).cos().powi(2);
                        let expected = match window {
                            W::Hann => c2,
                            W::Hamming => 0.08 + 0.92 * c2,
                            W::Blackman => c2 * (0.36 + 0.64 * c2),
                            W::Gaussian { sigma: 0. } => f64::from(r == 0.),
                            W::Gaussian { sigma } => (-r * r / (2. * sigma * sigma)).exp(),
                            _ => unreachable!(),
                        };
                        let actual = mask[[i, j, k]];
                        assert!((f64::from(actual) - expected).abs() < 6e-8);
                        assert_eq!(actual, mask[[nx - 1 - i, ny - 1 - j, nz - 1 - k]]);
                    }
                }
            }
        }
    }
}

// Half-wavelength pitch. References use scipy.signal.windows for linear
// apertures, half-angle identities for radial ones, and abs(rfft(w,65536)).
// Check absolute gain before normalization. Search all local maxima of the
// symmetric broadside cut by direct cosine summation, independent of the FFT.
fn check_cut(w: &[f64], gain: f64, half: usize, peak: usize, db: f64) {
    let total: f64 = w.iter().sum();
    assert!((total - gain).abs() < 2e-7 * gain);
    let center = (w.len() - 1) as f64 / 2.;
    let pressure = |bin: usize| {
        let phase = std::f64::consts::PI * bin as f64 / 32768.;
        w.iter()
            .enumerate()
            .map(|(i, &v)| v * ((i as f64 - center) * phase).cos())
            .sum::<f64>()
            .abs()
            / total
    };
    let p: Vec<_> = (0..=32768).map(pressure).collect();
    assert_eq!(p.iter().position(|&v| v <= 0.5), Some(half));
    let strongest = (1..32768)
        .filter(|&i| p[i] > p[i - 1] && p[i] >= p[i + 1])
        .max_by(|&i, &j| p[i].total_cmp(&p[j]))
        .unwrap();
    assert!(strongest.abs_diff(peak) <= 1);
    assert!((20. * p[strongest].log10() - db).abs() < 0.001);
}

#[test]
fn linear_and_planar_pressure_cuts() {
    for (kind, gain, half, peak, db) in [
        (
            A::Gaussian { sigma: 0.25 },
            37.81554365670709,
            849,
            2689,
            -32.36880511,
        ),
        (A::Hanning, 31.5, 1041, 2457, -31.46739975),
        (A::Blackman, 26.46, 1196, 3689, -58.11024288),
        (A::Hamming, 34.1, 940, 4575, -42.44548188),
    ] {
        check_cut(&kind.weight_vector(64), gain, half, peak, db);
    }
    for (kind, gain, half, peak, db) in [
        (
            W::Gaussian { sigma: 0.4 },
            194.265008735,
            1878,
            6927,
            -37.22953584,
        ),
        (W::Hann, 179.365409159, 2177, 5207, -33.9111301),
        (W::Hamming, 231.016176426, 1748, 6787, -32.306155),
        (W::Blackman, 131.108291051, 2434, 7669, -58.72789599),
    ] {
        let mask = weights((33, 25, 1), &kind);
        let cut: Vec<f64> = (0..33)
            .map(|i| (0..25).map(|j| f64::from(mask[[i, j, 0]])).sum())
            .collect();
        check_cut(&cut, gain, half, peak, db);
    }
}
