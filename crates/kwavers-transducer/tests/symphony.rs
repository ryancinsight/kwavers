//! Free-field numerical qualification against an independent NumPy/SciPy
//! Rayleigh surrogate. Measurement reference: DOI 10.1016/j.isci.2026.118505,
//! Fig. 1 and Table 1. Inferred module layout, assumed 14 mm pitch and 1.2 mm
//! square faces. Unknown scan basis and drive calibration preclude hardware
//! parity claims. Published widths are comparison data, never pass criteria.
use eunomia::Complex64;
use kwavers_math::geometry::delays::focus_phase_delays;
use kwavers_transducer::{
    rayleigh_pressure, PlanarAperture, PlanarApertureShape, RayleighIntegralSpec,
};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

const F: f64 = 524_000.0;
const C: f64 = 1480.0;
const STEPS: usize = 16;

fn faces(target: [f64; 3]) -> Vec<PlanarAperture> {
    let mut centers = Vec::with_capacity(6144);
    let mut tile = |x: f64, y: f64| {
        for i in 0..8 {
            for j in 0..8 {
                centers.push([
                    x * 0.014 + (f64::from(i) - 3.5) * 0.0015,
                    y * 0.014 + (f64::from(j) - 3.5) * 0.0015,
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
    let mut baseline = None;
    for (target, peak, axes, extent, oracle, measured) in [
        (
            [0., 0., 0.04],
            [0., 0., 0.039921],
            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            [1.5, 1.5, 5.],
            [1.919, 1.919, 6.500],
            [2.3, 2.2, 7.2],
        ),
        (
            [-0.08, -0.08, 0.17],
            [-0.079036, -0.079036, 0.167671],
            [[s, -s, 0.], [s * b, s * b, 2. * a * s], [-a, -a, b]],
            [4., 5., 40.],
            [5.267, 6.189, 50.303],
            [6.1, 6.5, 57.2],
        ),
    ] {
        let tiles = faces(target);
        let (coarse, _) = widths(&tiles, peak, axes, extent, 2);
        let (fine, p) = widths(&tiles, peak, axes, extent, 3);
        let loss = 20.0 * (p / *baseline.get_or_insert(p)).log10();
        let delta = std::array::from_fn::<_, 3, _>(|i| fine[i] - measured[i]);
        eprintln!("target {target:?} m: FWHM {fine:?} mm, minus Table 1 {delta:?} mm, relative peak {loss:.3} dB");
        for i in 0..3 {
            assert!((fine[i] - oracle[i]).abs() < 0.005 * oracle[i]);
            assert!((fine[i] - coarse[i]).abs() < 0.002 * oracle[i]);
        }
        if target[0] < 0.0 {
            assert!((loss + 9.631).abs() < 0.02);
        }
    }
}
