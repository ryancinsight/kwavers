//! Regression tests for [`CalibrationManager`] (#1356, #1357, #1359).

use super::CalibrationManager;
use kwavers_core::error::{KwaversError, NumericalError};
use kwavers_grid::Grid;
use leto::{Array2, Array3};

/// Deterministic standard-normal samples (xorshift64* + Box–Muller), so the
/// tracking tests do not depend on a random-number crate.
struct Gaussian(u64);

impl Gaussian {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn sample(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// #1356: with the discrete white-noise-acceleration `Q` (Bar-Shalom, Li &
/// Kirubarajan 2001, §6.3.2, eq. 6.3.2-4) the filter tracks a
/// piecewise-constant-velocity element (0.01 m/s that reverses at 5 s) at
/// 100 Hz better than the raw 0.1 mm measurements. With every `Q` entry scaled
/// by dt⁴ the velocity froze and the filtered error was ≈ 5× the raw error.
#[test]
fn kalman_filter_beats_raw_measurements_on_constant_velocity_track() {
    let dt = 0.01;
    let sigma = 1e-4_f64;
    let mut noise = Gaussian(0x9E37_79B9_7F4A_7C15);
    let mut manager = CalibrationManager::new();
    let (mut raw_sq, mut filtered_sq, mut count) = (0.0_f64, 0.0_f64, 0.0_f64);
    for step in 1..=1000 {
        let t = dt * f64::from(step);
        let truth = if t < 5.0 {
            0.01 * t
        } else {
            0.01f64.mul_add(-(t - 5.0), 0.05)
        };
        let mut measured = Array2::zeros([1, 3]);
        measured[[0, 0]] = sigma.mul_add(noise.sample(), truth);
        measured[[0, 1]] = sigma * noise.sample();
        measured[[0, 2]] = sigma * noise.sample();
        let filtered = manager
            .process_external_tracking(&measured, sigma, t)
            .expect("tracking update");
        if t >= 1.0 {
            raw_sq += (measured[[0, 0]] - truth).powi(2);
            filtered_sq += (filtered[[0, 0]] - truth).powi(2);
            count += 1.0;
        }
    }
    let raw = (raw_sq / count).sqrt();
    let filtered = (filtered_sq / count).sqrt();
    assert!(
        filtered < raw,
        "filtered RMS {filtered} m must be below raw RMS {raw} m"
    );
}

/// #1359: exact ranges recover the true position. Subtracting the reference
/// range equation `|x − p_0|² = d_0²` from `|x − p_i|² = d_i²` gives
/// `2(p_i − p_0)·x = |p_i|² − |p_0|² − d_i² + d_0²` (Caffery 2000, IEEE VTC
/// Fall, §II); the old right-hand side gave (−8.7, −9.3, −9.5) mm.
#[test]
fn triangulation_recovers_true_position_from_exact_ranges() {
    let mm = 1e-3_f64;
    let reflectors = [
        [0.0, 0.0, 0.0],
        [20.0 * mm, 0.0, 0.0],
        [0.0, 20.0 * mm, 0.0],
        [0.0, 0.0, 20.0 * mm],
        [20.0 * mm, 20.0 * mm, 10.0 * mm],
    ];
    let truth = [5.0 * mm, 8.0 * mm, 12.0 * mm];
    let ranges: Vec<f64> = reflectors
        .iter()
        .map(|r| {
            let d = [truth[0] - r[0], truth[1] - r[1], truth[2] - r[2]];
            d[2].mul_add(d[2], d[0].mul_add(d[0], d[1] * d[1])).sqrt()
        })
        .collect();
    let solution = CalibrationManager::new()
        .triangulate_position(&ranges, &reflectors)
        .expect("well-posed triangulation");
    for axis in 0..3 {
        assert!(
            (solution[axis] - truth[axis]).abs() < 1e-12,
            "axis {axis}: {} m vs {} m",
            solution[axis],
            truth[axis]
        );
    }
}

/// Coplanar reflectors cannot fix the out-of-plane coordinate: the
/// rank-revealing solve refuses them instead of returning a guess.
#[test]
fn triangulation_refuses_coplanar_reflectors() {
    let reflectors = [
        [0.0, 0.0, 0.0],
        [0.02, 0.0, 0.0],
        [0.0, 0.02, 0.0],
        [0.02, 0.02, 0.0],
    ];
    let result = CalibrationManager::new().triangulate_position(&[0.01; 4], &reflectors);
    assert!(
        matches!(
            result,
            Err(KwaversError::Numerical(NumericalError::SolverFailed { .. }))
        ),
        "coplanar reflectors gave {result:?}"
    );
}

/// #1357: a peak on the grid boundary used to reach `0 − 1` on `usize`
/// because `min_separation = (λ/2 [m]) as usize = 0`.
#[test]
fn self_calibration_with_boundary_peak_does_not_panic() {
    let grid = Grid::uniform(16, 1e-4).expect("grid");
    let mut field = Array3::zeros([16, 16, 16]);
    field[[0, 0, 0]] = 1.0;
    field[[15, 15, 15]] = 1.0;
    let positions = CalibrationManager::new()
        .self_calibrate(&field, &grid, &[[0.0, 0.0, 0.0]], 1.0e6, 1540.0)
        .expect("calibration runs");
    assert_eq!(positions.shape()[0], 0, "face voxels are never peaks");
}

/// #1357: the threshold is 3 × `√(Σp²/N)` (the old `√(Σp²)/N` was √N = 181
/// times too low here and let the 1 % bumps through), peaks closer than
/// `λ/2` (8 cells at 0.1 mm) on every axis merge into the stronger one, and
/// peaks are reported in metres so they match reflectors given in metres.
#[test]
fn self_calibration_thresholds_on_rms_and_separates_by_half_wavelength() {
    let grid = Grid::uniform(32, 1e-4).expect("grid");
    let mut field = Array3::zeros([32, 32, 32]);
    field[[16, 16, 16]] = 1.0;
    field[[16, 16, 17]] = 1.0; // plateau: one echo, not two
    field[[16, 16, 28]] = 0.5; // second echo, 12 cells away
    field[[3, 3, 3]] = 0.01; // noise-level bumps below 3 × RMS
    field[[28, 5, 20]] = 0.01;
    let at = |i, j, k| {
        let (x, y, z) = grid.indices_to_coordinates(i, j, k);
        [x, y, z]
    };
    let reflectors = [at(3, 3, 3), at(16, 16, 16), at(16, 16, 28)];
    let positions = CalibrationManager::new()
        .self_calibrate(&field, &grid, &reflectors, 1.0e6, 1540.0)
        .expect("calibration runs");
    assert_eq!(positions.shape()[0], 2, "two echoes: {positions:?}");
    for (row, expected) in [reflectors[1], reflectors[2]].iter().enumerate() {
        for axis in 0..3 {
            assert_eq!(positions[[row, axis]], expected[axis]);
        }
    }
}
