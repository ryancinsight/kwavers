//! Cross-repository acoustic consumer of Athena #259. Direct focusing remains
//! the reference. Fit an optional superposition of helical drives to a *ring*
//! pressure target, then propagate the resulting element weights separately.
//! The seeded disc is a synthetic control, independent of December's RAND64.
use athena_core::{
    AbsoluteTolerance, Complex64 as C, ComplexLassoWorkspace, ConvergencePolicy, LassoMethod,
    LassoOptions, RelativeTolerance, Termination,
};
use athena_leto::BorrowedComplexRectangularOperator;
use kwavers_analysis::signal_processing::azimuthal::ring_spectrum;
use kwavers_math::fft::Complex64 as Pressure;
use kwavers_source::phased_array::{wavenumber, PhaseLaw};
use std::f64::consts::TAU;

const ZERO: C = C::new(0.0, 0.0);
const FOCUS: [f64; 3] = [0.0, 0.0, 0.030];
const MODES: [i32; 7] = [-3, -2, -1, 0, 1, 2, 3];

fn unit(phase: f64) -> C {
    C::new(phase.cos(), phase.sin())
}

fn array(circular: bool) -> Vec<[f64; 3]> {
    let mut seed = 1979_u32;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / (f64::from(u32::MAX) + 1.0)
    };
    (0..64)
        .map(|i| {
            let (r, theta) = if circular {
                (0.009, TAU * f64::from(i) / 64.0)
            } else {
                (0.012 * uniform().sqrt(), TAU * uniform())
            };
            [r * theta.cos(), r * theta.sin(), 0.0]
        })
        .collect()
}

fn direct(elements: &[[f64; 3]], charge: i32, k: f64) -> Vec<C> {
    let law = PhaseLaw::new().focusing(FOCUS, k).helical(
        charge,
        [0.0; 3],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    );
    elements.iter().map(|&p| unit(law.phase(p))).collect()
}

// Free-space monopole field, scaled by focal distance and element count.
// The pressure convention is exp(-ikR) for positive drive phase.
fn field(elements: &[[f64; 3]], drives: &[C], k: f64, r: f64, theta: f64) -> C {
    let x = r * theta.cos();
    let y = r * theta.sin();
    elements
        .iter()
        .zip(drives)
        .fold(ZERO, |acc, (p, &w)| {
            let distance = (p[0] - x).hypot(p[1] - y).hypot(FOCUS[2]);
            acc + w * unit(-k * distance).scale(FOCUS[2] / distance)
        })
        .scale(1.0 / elements.len() as f64)
}

#[test]
fn focused_and_circular_held_out_fields() {
    let k = wavenumber(1e6, 1500.0);
    let radius = 0.0016;
    let mut work = ComplexLassoWorkspace::new(64, MODES.len()).expect("workspace");
    for circular in [true, false] {
        let elements = array(circular);
        let basis = MODES.map(|m| direct(&elements, m, k));
        let mut matrix = Vec::new();
        let mut rhs = Vec::new();
        for i in 0..64 {
            let phi = TAU * f64::from(i) / 64.0;
            matrix.extend(
                basis
                    .iter()
                    .map(|drive| field(&elements, drive, k, radius, phi)),
            );
            rhs.push(unit(phi).scale(0.5));
        }
        let op =
            BorrowedComplexRectangularOperator::new(64, MODES.len(), &matrix).expect("operator");
        let mut baseline = None;
        for fit in [
            None,
            Some((LassoMethod::Fista, 0.0)),
            Some((LassoMethod::Ista, 0.1)),
            Some((LassoMethod::Fista, 0.1)),
        ] {
            let mut drives = if let Some((method, lambda)) = fit {
                let mut weights = [ZERO; 7];
                let options = LassoOptions {
                    method,
                    lambda,
                    initial_lipschitz: 16.0,
                    policy: ConvergencePolicy::new(
                        AbsoluteTolerance::from_residual_units(1e-8),
                        RelativeTolerance::from_ratio(0.0),
                        5000,
                    )
                    .expect("policy"),
                };
                let report = work
                    .solve(&op, &rhs, &mut weights, options, |_| {})
                    .expect("fit");
                assert_eq!(report.termination, Termination::Converged, "{report:?}");
                assert!(report.state.kkt <= report.threshold);
                if circular {
                    assert!(weights[4].norm() > 0.1);
                }
                if lambda > 0.0 {
                    assert_eq!(report.state.nonzeros, if circular { 1 } else { 5 });
                }
                (0..elements.len())
                    .map(|i| {
                        basis
                            .iter()
                            .zip(weights)
                            .fold(ZERO, |acc, (column, w)| acc + column[i] * w)
                    })
                    .collect()
            } else {
                direct(&elements, 1, k)
            };
            // Fix drive RMS for a fair pressure comparison.
            let rms = (drives.iter().map(|d| d.norm_sqr()).sum::<f64>() / 64.0).sqrt();
            assert!(rms > 0.0 && rms.is_finite());
            for drive in &mut drives {
                *drive = drive.scale(1.0 / rms);
            }
            let pressure = |r, angle| {
                let p = field(&elements, &drives, k, r, angle);
                Pressure::new(p.re, p.im)
            };
            let ring: Vec<_> = (0..128)
                .map(|j| pressure(radius, TAU * (f64::from(j) + 0.5) / 128.0))
                .collect();
            let result = ring_spectrum(&ring, pressure(0.0, 0.0)).expect("spectrum");
            let purity = result.purity(1).expect("charge one");
            let amplitude = result.mean_amplitude;
            eprintln!("circular={circular} fit={fit:?} purity={purity:.10} amplitude={amplitude:.10} winding={:?}",result.winding);
            assert!((result.winding.expect("defined winding") - 1.0).abs() < 1e-10);
            assert!(purity > 0.5 && amplitude > 0.05);
            if fit.is_none() {
                baseline = Some(amplitude);
            }
            if circular {
                assert!((purity - 1.0).abs() < 1e-10);
                assert!((amplitude - baseline.expect("direct first")).abs() < 1e-8);
            } else {
                // Independent NumPy monopole matrix, SVD least squares and
                // cyclic coordinate minimization for the penalized objective.
                let (expected_purity, expected_amplitude) = match fit {
                    None => (0.984_785_130_880_393_3, 0.493_341_124_131_771_34),
                    Some((_, 0.0)) => (0.999_966_546_270_626_8, 0.483_700_358_445_462_7),
                    Some(_) => (0.999_048_265_150_572_7, 0.488_915_226_491_613_8),
                };
                assert!((purity - expected_purity).abs() < 1e-7);
                assert!((amplitude - expected_amplitude).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn archived_steered_vortex_case_b() {
    // Kwavers' 1 MHz direct phase-law audit. Interpolate real and imaginary
    // pressure separately, so a branch cut never enters the interpolation.
    let csv = include_str!(
        "../crates/kwavers-physics/tests/fixtures/steered_vortex_caseB_plane_focal.csv"
    );
    let mut grid = vec![Pressure::new(0.0, 0.0); 140 * 140];
    for line in csv.lines().skip(1) {
        let mut fields = line
            .split(',')
            .map(|s| s.parse::<f64>().expect("numeric CSV"));
        let mut next = || fields.next().expect("four columns");
        let index = |mm: f64| ((mm + 21.0) / 0.3).round() as usize;
        let (ix, iy) = (index(next()), index(next()));
        let amplitude = next();
        let phase = next().to_radians();
        grid[iy * 140 + ix] = Pressure::new(amplitude * phase.cos(), amplitude * phase.sin());
    }
    let sample = |x: f64, y: f64| {
        let (u, v) = ((x + 21.0) / 0.3, (y + 21.0) / 0.3);
        let j = v.floor() as usize * 140 + u.floor() as usize;
        let (s, t) = (u.fract(), v.fract());
        let row = |k: usize| grid[k] * (1.0 - s) + grid[k + 1] * s;
        row(j) * (1.0 - t) + row(j + 140) * t
    };
    let ring: Vec<_> = (0..256)
        .map(|i| {
            let theta = TAU * f64::from(i) / 256.0;
            sample(4.0 + 1.63 * theta.cos(), 0.1 + 1.63 * theta.sin())
        })
        .collect();
    let result = ring_spectrum(&ring, sample(4.0, 0.1)).expect("case B");
    // Independent NumPy FFT of the CSV, in the lab frame about (4,0.1) mm.
    assert!((result.purity(1).expect("m=1") - 0.729_602_488_002_467_5).abs() < 1e-10);
    assert!((result.purity(-1).expect("m=-1") - 0.006_998_172_451_196_954).abs() < 1e-10);
    assert!((result.winding.expect("winding") - 1.0).abs() < 1e-12);
    assert!((result.null_depth_db + 31.439_601_033_716_52).abs() < 1e-8);
    assert!((result.mean_amplitude - 5148.594_741_729_246).abs() < 1e-6);
}
