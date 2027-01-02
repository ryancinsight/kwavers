//! Regression tests for [`CalibrationManager`] (#1356, #1357, #1359).

use super::super::{
    units::{Millimeter, Millisecond},
    Time,
};
use super::{CalibrationManager, Instant, Length, Point, Position};

fn at(t: f64) -> Instant<f64> {
    Instant::new(Time::from_base(t)).expect("finite instant")
}
fn metres(x: f64) -> Length<f64> {
    Length::from_base(x)
}
fn origin() -> Point {
    [Position::from_base(0.0); 3]
}

use kwavers_core::error::{KwaversError, NumericalError};
use kwavers_grid::Grid;
use leto::Array3;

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
        let mut measured = vec![origin(); 1];
        measured[0][0] = Position::from_base(sigma.mul_add(noise.sample(), truth));
        measured[0][1] = Position::from_base(sigma * noise.sample());
        measured[0][2] = Position::from_base(sigma * noise.sample());
        let filtered = manager
            .process_external_tracking(&measured, metres(sigma), at(t))
            .expect("tracking update");
        if t >= 1.0 {
            raw_sq += (measured[0][0].into_base() - truth).powi(2);
            filtered_sq += (filtered[0][0].into_base() - truth).powi(2);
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
        .map(|&r| kwavers_math::geometry::distance3(truth, r))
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

#[test]
fn kalman_independent_elements_and_axes() {
    let (mut batch, mut single) = (CalibrationManager::new(), CalibrationManager::new());
    let mut many = vec![origin(); 3];
    let mut one = vec![origin(); 1];
    for time in [0.0, 0.01, 0.2, 0.201, 0.5] {
        many[0][1] = Position::from_base(time * 100.0);
        many[1][2] = Position::from_base(7.0 - time);
        many[2][0] = Position::from_base(time - 8.0);
        one[0][2] = many[1][2];
        let got = batch
            .process_external_tracking(&many, metres(0.1), at(time))
            .expect("batch");
        let expected = single
            .process_external_tracking(&one, metres(0.1), at(time))
            .expect("one");
        assert_eq!(got[1][2], expected[0][2]);
        assert_eq!(got[1][0], Position::from_base(0.0));
        assert_eq!(got[2][2], Position::from_base(0.0));
    }
}

#[test]
fn kalman_frame_noise_and_epoch() {
    let mut manager = CalibrationManager::new();
    let mut frame = vec![origin(); 1];
    frame[0][0] = Position::from_base(2.0);
    let first = manager
        .process_external_tracking(&frame, metres(1.0), at(0.0))
        .expect("epoch");
    assert_eq!(first[0][0], Position::from_base(1.0));
    frame[0][0] = Position::from_base(8.0);
    let second = manager
        .process_external_tracking(&frame, metres(0.0), at(1.0))
        .expect("exact");
    assert_eq!(second[0][0], Position::from_base(8.0));
    assert_eq!(manager.data().geometry_history.len(), 2);
    assert_eq!(
        manager.data().geometry_history[0].positions[0][0],
        Position::from_base(1.0)
    );
}

#[test]
fn kalman_failure_is_atomic_and_buffers_are_reused() {
    let mut manager = CalibrationManager::new();
    let mut frame = vec![origin(); 2];
    {
        // Column count is now part of the point type.
        assert!(manager
            .process_external_tracking(&[], metres(0.1), at(1.0))
            .is_err());
    }
    for noise in [-0.1, f64::NAN, f64::INFINITY, f64::MAX, f64::MIN_POSITIVE] {
        assert!(manager
            .process_external_tracking(&frame, metres(noise), at(0.0))
            .is_err());
    }
    assert!(manager.kalman_state.is_none());
    manager
        .process_external_tracking(&frame, metres(0.0), at(0.0))
        .expect("initial");
    let before = manager.kalman_state.as_ref().expect("initialized");
    let buffers = (before.tracks.as_ptr(), before.spare.as_ptr());
    let tracks = before.tracks.clone();
    let covariance = before.covariance;
    for t in [f64::INFINITY, f64::NAN] {
        assert!(Instant::new(Time::from_base(t)).is_err());
    }
    for time in [0.0, -1.0, f64::MAX] {
        assert!(manager
            .process_external_tracking(&frame, metres(0.1), at(time))
            .is_err());
    }
    assert!(manager
        .process_external_tracking(&[origin()], metres(0.1), at(0.1))
        .is_err());
    frame[0][0] = Position::from_base(1.0);
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        // The last finite case overflows velocity after a valid first row.
        frame[1][2] = Position::from_base(bad);
        assert!(manager
            .process_external_tracking(&frame, metres(0.0), at(0.01))
            .is_err());
    }
    let unchanged = manager.kalman_state.as_ref().expect("prior");
    assert_eq!(unchanged.tracks, tracks);
    assert_eq!(unchanged.covariance, covariance);
    assert_eq!(manager.data().geometry_history.len(), 1);
    assert_eq!(manager.last_calibration_time, at(0.0));
    frame[1][2] = Position::from_base(0.0);
    manager
        .process_external_tracking(&frame, metres(0.0), at(0.01))
        .expect("retry");
    let updated = manager.kalman_state.as_ref().expect("updated");
    assert_eq!(buffers, (updated.spare.as_ptr(), updated.tracks.as_ptr()));
}

#[test]
fn kalman_matches_exact_rational_conditioning() {
    // Exact Schur complements over the rationals, q = 1/100. Vary the
    // observation sigma and the step, starting at a positive timestamp.
    let mut manager = CalibrationManager::new();
    let mut frame = vec![origin(); 1];
    for (t, sigma, z, expected) in [
        (0.5, 0.5, 2.0, 1.666_701_385_272_367_6),
        (0.625, 0.25, -1.0, -0.435_984_831_155_685_26),
        (0.875, 0.125, 3.0, 2.554_651_714_508_654),
    ] {
        frame[0][0] = Position::from_base(z);
        let output = manager
            .process_external_tracking(&frame, metres(sigma), at(t))
            .expect("valid");
        assert!((output[0][0].into_base() - expected).abs() < 1e-14);
    }
    let state = manager.kalman_state.as_ref().expect("posterior");
    let block = state.covariance;
    assert!((state.tracks[0].velocity[0].into_base() - 5.201_277_093_490_056).abs() < 1e-14);
    assert!((block.position().into_base() - 0.013_740_725_275_099_641).abs() < 1e-14);
    assert!((block.cross().into_base() - 0.026_355_878_533_977_188).abs() < 1e-14);
    assert!((block.velocity().into_base() - 0.351_753_692_978_764_47).abs() < 1e-14);
}

#[test]
fn kalman_reuses_geometry_without_aliasing_history_or_partial_writes() {
    let mut manager = CalibrationManager::new();
    let mut frame = vec![origin(); 4096];
    let mut output = vec![origin(); 4096];
    let address = std::ptr::from_ref(&output[0][0]);
    frame[0][1] = Position::from_base(2.0);
    manager
        .process_external_tracking_into(&frame, metres(0.0), at(0.0), &mut output)
        .expect("initial");
    frame[0][1] = Position::from_base(8.0);
    frame[4095][2] = Position::from_base(f64::MAX);
    assert!(manager
        .process_external_tracking_into(&frame, metres(0.0), at(0.01), &mut output)
        .is_err());
    assert_eq!(output[0][1], Position::from_base(2.0));
    assert_eq!(manager.data().geometry_history.len(), 1);
    frame[4095][2] = Position::from_base(0.0);
    assert!(manager
        .process_external_tracking_into(&frame, metres(0.0), at(0.01), &mut [origin(); 3])
        .is_err());
    manager
        .process_external_tracking_into(&frame, metres(0.0), at(0.01), &mut output)
        .expect("retry");
    assert_eq!(output[0][1], Position::from_base(8.0));
    assert_eq!(address, std::ptr::from_ref(&output[0][0]));
    assert_eq!(
        manager.data().geometry_history[0].positions[0][1],
        Position::from_base(2.0)
    );
}

#[test]
fn kalman_scaled_units_confidence_and_timestamp() {
    let mut manager = CalibrationManager::new();
    let t = Instant::new(Time::from_unit::<Millisecond>(125.0)).expect("finite");
    let sigma = Length::from_unit::<Millimeter>(1.0);
    let z = [[Position::from_base(0.012); 3]];
    let result = manager
        .process_external_tracking(&z, sigma, t)
        .expect("metric");
    let control = CalibrationManager::new()
        .process_external_tracking(&z, metres(0.001), at(0.125))
        .expect("SI");
    assert_eq!(result, control);
    let snapshot = &manager.data().geometry_history[0];
    assert_eq!(snapshot.timestamp, at(0.125));
    assert_eq!(
        snapshot.confidence[0],
        super::Dimensionless::from_base(1.0 / 1.001)
    );
    assert_eq!(manager.get_confidence(), snapshot.confidence[0]);
}
