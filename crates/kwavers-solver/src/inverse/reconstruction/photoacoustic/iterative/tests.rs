//! Independent closed-form checks on a two-voxel, three-sensor phantom.

use super::*;
use crate::inverse::reconstruction::photoacoustic::time_of_flight::TimeOfFlight;

fn unit_operator(scale: f64) -> SparseTof {
    let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
    let sensors = [[-0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [1.25, 0.0, 0.0]];
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &sensors,
        sound_speed: 1.0,
        sampling_frequency: 1.0,
        n_time: 3,
    };
    tof.assemble(|_| scale).unwrap()
}

fn data(scale: f64) -> Array1<f64> {
    // A (time-major):
    // [ .75 0; .5 .5; 0 .75; .25 .75; .5 .5; .75 .25; 0 .25; 0 0; .25 0 ]
    // independent y = A * [2, 4]. The empty row carries intentionally
    // nonzero unsupported data, which cannot affect any algorithm.
    let samples = [1.5, 3.0, 3.0, 3.5, 3.0, 2.5, 1.0, 99.0, 0.5];
    Array1::from_shape_fn([9], |[row]| samples[row] * scale)
}

fn assert_values(actual: &Array1<f64>, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn normalized_sirt_and_art_are_scale_invariant() {
    for scale in [1.0, 1e-15] {
        let a = unit_operator(scale);
        let y = data(scale);
        for (algorithm, expected) in [
            (IterativeAlgorithm::SIRT, [31.0 / 12.0, 41.0 / 12.0]),
            (IterativeAlgorithm::ART, [2.0, 4.0]),
        ] {
            let mut workspace = IterationWorkspace::new(&algorithm, &a, &y, 3).unwrap();
            let mut image = Array1::from_shape_vec([2], vec![1.0, 1.0]).unwrap();
            workspace.step(&a, &mut image, &y, 1.0).unwrap();
            assert_values(&image, &expected);
        }
    }
}

#[test]
fn osem_interleaves_whole_sensor_traces_and_uses_subset_sensitivity() {
    for scale in [1.0, 1e-15] {
        let a = unit_operator(scale);
        let y = data(scale);
        for (subsets, expected) in [
            // One subset is MLEM: total sensitivities are [3, 3].
            (1, [31.0 / 12.0, 41.0 / 12.0]),
            // Sensors 0 and 2 first: sensitivity [2, 2], correction [4.75, 7.25].
            // Sensor 1 then sees the exact total pressure and leaves the image.
            (2, [2.375, 3.625]),
        ] {
            let mut workspace =
                IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets }, &a, &y, 3).unwrap();
            let mut image = workspace.initial_estimate();
            workspace.step(&a, &mut image, &y, 1.0).unwrap();
            assert_values(&image, &expected);
        }
    }
}

#[test]
fn osem_rejects_bad_subsets_and_negative_supported_data() {
    let a = unit_operator(1.0);
    let mut y = data(1.0);
    for subsets in [0, 4] {
        assert!(IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets }, &a, &y, 3).is_err());
    }
    y[0] = -1.0;
    assert!(IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets: 2 }, &a, &y, 3).is_err());
}

#[test]
fn osem_retains_voxels_in_subsets_with_no_sensitivity() {
    let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
    let sensors = [[-0.25, 0.0, 0.0], [1.25, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &sensors,
        sound_speed: 1.0,
        sampling_frequency: 1.0,
        n_time: 2,
    };
    let a = tof.assemble(|_| 1.0).unwrap();
    // First subset sees only voxel 0, second subset only voxel 1. Sensor 2
    // is out of record range for both voxels so arbitrary data are ignored.
    let y = Array1::from_shape_vec([6], vec![1.5, 3.0, 99.0, 0.5, 1.0, 99.0]).unwrap();
    let mut workspace =
        IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets: 2 }, &a, &y, 3).unwrap();
    let mut image = workspace.initial_estimate();
    workspace.step(&a, &mut image, &y, 1.0).unwrap();
    assert_values(&image, &[2.0, 4.0]);
    // With just sensor 0, voxel 1 is globally unobservable. Keep it at zero.
    let a = TimeOfFlight {
        sensors: &sensors[..1],
        ..tof
    }
    .assemble(|_| 1.0)
    .unwrap();
    let y = Array1::from_shape_vec([2], vec![1.5, 0.5]).unwrap();
    let mut workspace =
        IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets: 1 }, &a, &y, 1).unwrap();
    let mut image = workspace.initial_estimate();
    assert_values(&image, &[1.0, 0.0]);
    workspace.step(&a, &mut image, &y, 1.0).unwrap();
    assert_values(&image, &[2.0, 0.0]);
}

#[test]
fn smoothness_uses_actual_noncubic_shape_and_neumann_boundaries() {
    let grid = Grid::new(1, 2, 3, 1.0, 1.0, 1.0).unwrap();
    let methods = IterativeMethods {
        algorithm: IterativeAlgorithm::SIRT,
        iterations: 1,
        relaxation_factor: 1.0,
        regularization_parameter: 0.1,
        sound_speed: 1.0,
        sampling_frequency: 1.0,
    };
    let mut smoothing = Smoothing::new(&grid).unwrap();
    let mut constant = Array1::from_shape_fn([6], |_| 5.0);
    methods
        .apply_regularization(&mut constant, &mut smoothing)
        .unwrap();
    assert_values(&constant, &[5.0; 6]);
    // Impulse in the corner has two neighbors, not six or a cubically
    // inferred stencil. Neumann smoothing preserves the total sum.
    let mut impulse = Array1::from_shape_vec([6], vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    methods
        .apply_regularization(&mut impulse, &mut smoothing)
        .unwrap();
    assert_values(&impulse, &[0.8, 0.1, 0.0, 0.1, 0.0, 0.0]);
}
#[test]
fn osem_rejects_inconsistent_positive_measurement_after_zero_lock() {
    let a = unit_operator(1.0);
    // First subset (sensors 0,2) has zero observations on all supported rows.
    // Its exact multiplicative EM step therefore zeros both columns. Sensor
    // 1 subsequently observes positive data, which cannot be predicted by a
    // zero estimate. Do not silently divide by a floor or return a false image.
    let y = Array1::from_shape_vec([9], vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let mut workspace =
        IterationWorkspace::new(&IterativeAlgorithm::OSEM { subsets: 2 }, &a, &y, 3).unwrap();
    let mut image = workspace.initial_estimate();
    assert!(workspace.step(&a, &mut image, &y, 1.0).is_err());
}
