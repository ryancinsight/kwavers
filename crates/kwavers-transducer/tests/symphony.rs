//! Free-field numerical qualification against an independent NumPy/SciPy
//! Rayleigh surrogate. Measurement reference: DOI 10.1016/j.isci.2026.118505,
//! Fig. 1 and Table 1. Inferred module layout, effective 13 or 14 mm pitch and 1.2 mm
//! square faces. Unknown scan basis and drive calibration preclude hardware
//! parity claims. Measurement tolerances bound this approximation only.
use eunomia::Complex64;
use kwavers_math::geometry::delays::focus_phase_delays;
use kwavers_transducer::{
    rayleigh_pressure, PlanarAperture, PlanarApertureShape, RayleighIntegralSpec,
};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

const F: f64 = 524_000.0;
const C: f64 = 1480.0;
const STEPS: usize = 32;

fn faces(target: [f64; 3], pitch: f64) -> Vec<PlanarAperture> {
    let mut centers = Vec::with_capacity(6144);
    let mut tile = |x: f64, y: f64| {
        for i in 0..8 {
            for j in 0..8 {
                centers.push([
                    x * pitch + (f64::from(i) - 3.5) * 0.0015,
                    y * pitch + (f64::from(j) - 3.5) * 0.0015,
                    0.0,
                ]);
            }
        }
    };
    for i in 0..8 {
        for j in 0..8 {
            tile(f64::from(i) - 3.5, f64::from(j) - 3.5);
        }
    }
    for sign in [-1.0, 1.0] {
        for (radius, n) in [(4.5, 2), (5.5, 1)] {
            for u in -n..=n {
                tile(sign * radius, f64::from(u));
                tile(f64::from(u), sign * radius);
            }
        }
    }
    assert_eq!(centers.len(), 6144);
    let phases = focus_phase_delays(&centers, target, F, C).unwrap();
    centers
        .into_iter()
        .zip(phases.iter().copied())
        .map(|(center, phase)| {
            PlanarAperture::oriented(
                center,
                [0., 0., 1.],
                [1., 0., 0.],
                PlanarApertureShape::Rectangle {
                    width_m: 0.0012,
                    height_m: 0.0012,
                },
                Complex64::from_polar(1.0, phase),
            )
            .unwrap()
        })
        .collect()
}

fn widths(
    faces: &[PlanarAperture],
    peak: [f64; 3],
    axes: [[f64; 3]; 3],
    extent_mm: [f64; 3],
    order: usize,
) -> ([f64; 3], f64) {
    let mut points = vec![peak];
    for (axis, extent) in axes.into_iter().zip(extent_mm) {
        for sign in [-1.0, 1.0] {
            for step in 1..=STEPS {
                let distance = 0.001 * sign * extent * step as f64 / STEPS as f64;
                points.push(std::array::from_fn(|i| peak[i] + axis[i] * distance));
            }
        }
    }
    let spec = RayleighIntegralSpec::new(TAU * F / C, 0.0, order, order).unwrap();
    let p = rayleigh_pressure(&points, faces, &spec).unwrap();
    let amplitude = p[0].norm();
    assert!(amplitude.is_finite() && amplitude > 0.0);
    let crossing = |cut: usize| {
        let mut last = 1.0;
        for step in 1..=STEPS {
            let next = p[cut * STEPS + step].norm() / amplitude;
            assert!(next <= 1.001, "reference center misses local maximum");
            if next <= 0.5 {
                return (step - 1) as f64 + (last - 0.5) / (last - next);
            }
            last = next;
        }
        panic!("unbracketed half-pressure crossing")
    };
    (
        std::array::from_fn(|i| {
            (crossing(i * 2) + crossing(i * 2 + 1)) * extent_mm[i] / STEPS as f64
        }),
        amplitude,
    )
}

#[test]
fn symphony_beam_aligned_steering() {
    let s = FRAC_1_SQRT_2;
    let d = 80.0_f64.hypot(80.).hypot(170.);
    let a = 80. / d;
    let b = 170. / d;
    // Local maxima independently located by SciPy Nelder-Mead, rounded to
    // 1 µm. Steering is programmed at the nominal target, never the peak.
    let q = 1.0 / 5.0_f64.sqrt();
    let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    // scripts/symphony_reference.py supplies peaks, widths and relative levels.
    // Compare the axis-selected effective pitch with the initial geometry.
    let mut baseline = [None; 2];
    let mut errors = [[0.; 2]; 2];
    for (target, axes, extent, measured, models) in [
        (
            [0.0, 0.0, 0.04],
            identity,
            [1.5, 1.5, 5.0],
            [2.3, 2.2, 7.2],
            [
                ([0.0, -0.0, 0.0399213], [1.9189, 1.9189, 6.4998], 0.0),
                ([0.0, -0.0, 0.0399083], [1.9706, 1.9706, 6.7812], 0.0),
            ],
        ),
        (
            [0.0, -0.08, 0.04],
            [[1., 0., 0.], [0., q, 2. * q], [0., -2. * q, q]],
            [2.0, 3.0, 8.0],
            [2.6, 3.2, 11.8],
            [
                (
                    [0.0, -0.0797918, 0.0397577],
                    [2.5002, 3.5312, 7.8026],
                    -3.1399,
                ),
                (
                    [-0.0, -0.0797, 0.0396907],
                    [2.6573, 3.8943, 9.3569],
                    -3.5604,
                ),
            ],
        ),
        (
            [0.0, 0.0, 0.1],
            identity,
            [3.0, 3.0, 14.0],
            [3.4, 3.7, 18.4],
            [
                ([-0.0, -0.0, 0.0996357], [3.0962, 3.0962, 15.8419], -4.1225),
                ([-0.0, 0.0, 0.0995373], [3.2627, 3.2627, 17.5522], -4.3473),
            ],
        ),
        (
            [0.0, 0.0, 0.17],
            identity,
            [4.0, 4.0, 32.0],
            [5.2, 5.1, 40.7],
            [
                ([0.0, 0.0, 0.1686392], [4.6963, 4.6963, 36.2782], -7.7327),
                ([0.0, -0.0, 0.1682274], [4.9982, 4.9982, 41.0934], -8.0512),
            ],
        ),
        (
            [-0.08, -0.08, 0.17],
            [[s, -s, 0.], [s * b, s * b, 2. * a * s], [-a, -a, b]],
            [4.0, 5.0, 42.0],
            [6.1, 6.5, 57.2],
            [
                (
                    [-0.0790359, -0.0790359, 0.1676713],
                    [5.2671, 6.189, 50.3026],
                    -9.6311,
                ),
                (
                    [-0.0787133, -0.0787133, 0.1669423],
                    [5.6267, 6.6219, 58.1533],
                    -9.9964,
                ),
            ],
        ),
    ] {
        for (index, (peak, oracle, level)) in models.into_iter().enumerate() {
            let pitch = [0.014, 0.013][index];
            let tiles = faces(target, pitch);
            let (coarse, _) = widths(&tiles, peak, axes, extent, 3);
            let (fine, p) = widths(&tiles, peak, axes, extent, 4);
            let loss = 20.0 * (p / *baseline[index].get_or_insert(p)).log10();
            let delta = std::array::from_fn::<_, 3, _>(|i| fine[i] - measured[i]);
            eprintln!("pitch {pitch} m, target {target:?} m: FWHM {fine:?} mm, minus Table 1 {delta:?} mm, relative peak {loss:.3} dB");
            assert!((loss - level).abs() < 0.02);
            let group = usize::from(target[1] != 0.);
            for i in 0..3 {
                assert!((fine[i] - oracle[i]).abs() < 0.005 * oracle[i]);
                assert!((fine[i] - coarse[i]).abs() < 0.002 * oracle[i]);
                let error = delta[i].abs() / measured[i];
                errors[index][group] += error / [9., 6.][group];
                if index == 1 {
                    assert!(error < 0.25);
                }
            }
        }
    }
    // Retrospective regression bounds, never clinical tolerances.
    eprintln!("mean absolute fractional errors [on-axis, steered]: {errors:?}");
    assert!(errors[1][0] < 0.07 && errors[1][1] < 0.10);
    assert!(errors[1][0] < errors[0][0] && errors[1][1] < errors[0][1]);
}
