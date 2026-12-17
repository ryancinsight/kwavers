use super::interpolator::UtilConservativeInterpolator;
use super::mode::ConservationMode;
use eunomia::assert_relative_eq;
use kwavers_grid::Grid;
use leto::Array3;

/// Transfer from a grid to itself must be the identity.
/// Conservation error must be < 1e-12.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_conservative_interpolator_same_grid() {
    let grid = Grid::new(16, 16, 16, 0.1, 0.1, 0.1).unwrap();
    let interpolator =
        UtilConservativeInterpolator::new(&grid, &grid, ConservationMode::Energy).unwrap();

    let mut source = Array3::zeros((16, 16, 16));
    source[[8, 8, 8]] = 1.0;

    let mut target = Array3::zeros((16, 16, 16));
    interpolator.transfer(&source, &mut target).unwrap();

    assert_relative_eq!(target[[8, 8, 8]], 1.0, epsilon = 1e-12);
    assert!(
        interpolator.verify_conservation(&source, &target) < 1e-12,
        "Conservation error too large"
    );
}

/// 2:1 coarsening of a uniform field must yield a uniform target.
/// Conservation error < 1e-10.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_conservative_interpolator_coarsening() {
    let source_grid = Grid::new(32, 32, 32, 0.1, 0.1, 0.1).unwrap();
    let target_grid = Grid::new(16, 16, 16, 0.2, 0.2, 0.2).unwrap();

    let interpolator =
        UtilConservativeInterpolator::new(&source_grid, &target_grid, ConservationMode::Mass)
            .unwrap();

    let source = Array3::from_elem([32, 32, 32], 1.0);
    let mut target = Array3::zeros((16, 16, 16));
    interpolator.transfer(&source, &mut target).unwrap();

    for &val in target.iter() {
        assert_relative_eq!(val, 1.0, epsilon = 1e-10);
    }

    let err = interpolator.verify_conservation(&source, &target);
    assert!(
        err < 1e-10,
        "Conservation error {err:.2e} exceeds tolerance"
    );
}

/// 1:2 refinement of a localized field: integral must be preserved.
/// Conservation error < 1e-10.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_conservative_interpolator_refinement() {
    let source_grid = Grid::new(8, 8, 8, 0.2, 0.2, 0.2).unwrap();
    let target_grid = Grid::new(16, 16, 16, 0.1, 0.1, 0.1).unwrap();

    let interpolator =
        UtilConservativeInterpolator::new(&source_grid, &target_grid, ConservationMode::Energy)
            .unwrap();

    let mut source = Array3::zeros((8, 8, 8));
    source[[4, 4, 4]] = 8.0;

    let mut target = Array3::zeros((16, 16, 16));
    interpolator.transfer(&source, &mut target).unwrap();

    let err = interpolator.verify_conservation(&source, &target);
    assert!(
        err < 1e-10,
        "Conservation error {err:.2e} exceeds tolerance"
    );
}

/// Polynomial field f(x,y,z) = x + 2y + 3z: integral must be conserved on 2:1 coarsening.
/// Conservation error < 1e-10 (Grandy 1999).
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_conservation_polynomial_field() {
    let source_grid = Grid::new(20, 20, 20, 0.05, 0.05, 0.05).unwrap();
    let target_grid = Grid::new(10, 10, 10, 0.10, 0.10, 0.10).unwrap();

    let interpolator =
        UtilConservativeInterpolator::new(&source_grid, &target_grid, ConservationMode::All)
            .unwrap();

    let mut source = Array3::zeros((20, 20, 20));
    for iz in 0..20 {
        for iy in 0..20 {
            for ix in 0..20 {
                let x = ix as f64 * 0.05;
                let y = iy as f64 * 0.05;
                let z = iz as f64 * 0.05;
                source[[ix, iy, iz]] = x + 2.0 * y + 3.0 * z;
            }
        }
    }

    let mut target = Array3::zeros((10, 10, 10));
    interpolator.transfer(&source, &mut target).unwrap();

    let err = interpolator.verify_conservation(&source, &target);
    assert!(
        err < 1e-10,
        "Conservation error {err:.2e} exceeds tolerance"
    );
}

#[test]
fn test_conservation_mode_enum() {
    assert_eq!(ConservationMode::Mass, ConservationMode::Mass);
    assert_ne!(ConservationMode::Mass, ConservationMode::Energy);
}

fn check_identity(origin: [f64; 3], pitch: f64) {
    let mut grid = Grid::new(4, 3, 2, pitch, pitch, pitch).unwrap();
    grid.origin = origin;
    let plan = UtilConservativeInterpolator::new(&grid, &grid, ConservationMode::Mass).unwrap();
    let mut source = Array3::zeros((4, 3, 2));
    source[[1, 2, 0]] = 5.0;
    let mut target = Array3::zeros((4, 3, 2));
    plan.transfer(&source, &mut target).unwrap();
    assert_eq!(target[[1, 2, 0]], 5.0);
    assert_eq!(plan.nnz(), 24);
}

#[test]
fn translated_identity() {
    check_identity([0.25, -0.5, 0.125], 0.001);
}

#[test]
fn micron_identity() {
    check_identity([0.0; 3], 1e-6);
}

#[test]
fn partial_cell_integrates_only_covered_fraction() {
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    let mut target_grid = grid.clone();
    target_grid.origin[0] = 0.5;
    let plan =
        UtilConservativeInterpolator::new(&grid, &target_grid, ConservationMode::Mass).unwrap();
    let source = Array3::from_elem([2, 2, 2], 2.0);
    let mut target = Array3::zeros((2, 2, 2));
    plan.transfer(&source, &mut target).unwrap();
    assert_eq!(target[[0, 0, 0]], 2.0);
    assert_eq!(target[[1, 0, 0]], 1.0);
}

#[test]
fn tiny_integral_loss_is_relative() {
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    let plan = UtilConservativeInterpolator::new(&grid, &grid, ConservationMode::Mass).unwrap();
    let mut source = Array3::zeros((2, 2, 2));
    source[[1, 0, 0]] = 1e-18;
    let target = Array3::zeros((2, 2, 2));
    assert_eq!(plan.verify_conservation(&source, &target), 1.0);
}

#[test]
fn translated_strided_remap_matches_integer_subcell_counts() {
    // Each target covers 3 x 2 x 1 integer subcells. Enumerate each one
    // independently of the production interval sweep, including exterior zeros.
    let mut src = Grid::new(4, 2, 2, 2.0, 3.0, 1.0).unwrap();
    src.origin = [-4.0, 5.0, 1.0];
    let mut tgt = Grid::new(3, 4, 2, 3.0, 2.0, 1.0).unwrap();
    tgt.origin = [-5.0, 4.0, 1.0];
    let mut backing = Array3::zeros((2, 2, 4));
    for (i, v) in backing.iter_mut().enumerate() {
        *v = i as f64 - 3.0;
    }
    let view = backing.permute([2, 1, 0]).unwrap();
    let plan = UtilConservativeInterpolator::new(&src, &tgt, ConservationMode::Momentum).unwrap();
    assert_eq!(plan.source_coverage(), 1.0);
    let out = plan.remap(&view).unwrap();
    for i in 0..3 {
        for j in 0..4 {
            for k in 0..2 {
                let mut sum = 0.0;
                for x in 3 * i..3 * i + 3 {
                    for y in 2 * j..2 * j + 2 {
                        if (1..=8).contains(&x) && (1..=6).contains(&y) {
                            sum += backing[[k, (y - 1) / 3, (x - 1) / 2]];
                        }
                    }
                }
                assert!((out[[i, j, k]] - sum / 6.0).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn translated_micron_refinement_has_nonzero_weights() {
    let mut src = Grid::new(2, 2, 2, 2e-6, 2e-6, 2e-6).unwrap();
    let mut tgt = Grid::new(4, 4, 4, 1e-6, 1e-6, 1e-6).unwrap();
    src.origin = [0.125, -0.5, 0.25];
    tgt.origin = src.origin;
    let plan = UtilConservativeInterpolator::new(&src, &tgt, ConservationMode::Energy).unwrap();
    let mut field = Array3::zeros(src.dimensions());
    field[[1, 0, 1]] = 8.0;
    let result = plan.remap(&field.view()).unwrap();
    assert_eq!(result[[3, 1, 2]], 8.0);
    assert_eq!(result[[1, 1, 2]], 0.0);
    assert!(plan.verify_conservation(&field, &result) < 1e-12);
}

#[test]
fn audit_zero_and_invalid_inputs_are_explicit() {
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    let plan = UtilConservativeInterpolator::new(&grid, &grid, ConservationMode::Energy).unwrap();
    let zero = Array3::zeros(grid.dimensions());
    assert_eq!(plan.verify_conservation(&zero, &zero), 0.0);
    assert!(plan
        .verify_conservation(&zero, &Array3::ones(grid.dimensions()))
        .is_infinite());
    assert!(plan
        .verify_conservation(&zero, &Array3::zeros((1, 2, 2)))
        .is_infinite());
    assert!(UtilConservativeInterpolator::relative_integral_error(
        &zero.view(),
        &grid,
        &zero.view(),
        &grid
    )
    .is_err());
    let mut bad = grid.clone();
    bad.origin[1] = f64::NAN;
    assert!(UtilConservativeInterpolator::new(&bad, &grid, ConservationMode::All).is_err());
}

/// #1797: per-target-cell coverage is the separable covered fraction, so a
/// relaxed coupler update can leave uncovered cells untouched.
#[test]
fn target_coverage_is_covered_fraction_of_each_target_cell() {
    let source = Grid::new(4, 1, 1, 1.0, 1.0, 1.0).unwrap();
    let mut target = source.clone();
    target.origin[0] = 2.5;
    let plan = UtilConservativeInterpolator::new(&source, &target, ConservationMode::All).unwrap();
    let coverage: Vec<f64> = (0..4).map(|i| plan.target_coverage(i, 0, 0)).collect();
    assert_eq!(coverage, [1.0, 0.5, 0.0, 0.0]);
    assert_eq!(plan.target_coverage(4, 0, 0), 0.0);
    let field = Array3::from_elem([4, 1, 1], 2.0);
    let remapped = plan.remap(&field.view()).unwrap();
    for (i, c) in coverage.iter().enumerate() {
        assert_eq!(remapped[[i, 0, 0]], c * 2.0);
    }
}
