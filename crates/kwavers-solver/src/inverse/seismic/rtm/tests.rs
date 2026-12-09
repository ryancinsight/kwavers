use super::*;
use kwavers_grid::Grid;
use leto::Array3;

/// Zero-lag imaging condition: I(x) = S(x)·R(x).
///
/// For S=1, R=1: I = 1.  Image shape must match grid dimensions.
#[test]
fn zero_lag_unit_fields_produces_unit_image() {
    let grid = Grid::new(10, 10, 10, 1e-3, 1e-3, 1e-3).unwrap();
    // Imaging-condition scope only: the Laplacian filter is covered by
    // its own tests below (a correct high-pass maps this uniform image
    // to zero, which would mask the condition under test).
    let processor = RtmProcessor::new(RtmSettings {
        imaging_condition: ImagingCondition::ZeroLag,
        apply_laplacian: false,
        ..RtmSettings::default()
    });

    let source_field = Array3::ones((10, 10, 10));
    let receiver_field = Array3::ones((10, 10, 10));

    let image = processor
        .migrate(&source_field, &receiver_field, &grid)
        .unwrap();

    assert_eq!(image.shape(), [10, 10, 10]);
    // I(x) = 1·1 = 1 everywhere.
    assert!(
        image.iter().all(|&v| (v - 1.0).abs() < f64::EPSILON),
        "centre = {}",
        image[[5, 5, 5]]
    );
}

/// Normalized (source-illumination-compensated) imaging condition.
///
/// Formula: I_norm(x) = S(x)·R(x) / (S²(x) + ε)
///
/// Test case:
///   S = 3.0, R = 6.0  →  I_norm = 3·6 / 9 = 18/9 = 2.0
///
/// Verifies amplitude is preserved (not collapsed to ±1 as incorrect NCC
/// would produce) and that the illumination compensation correctly removes
/// the source amplitude envelope.
#[test]
fn normalized_condition_gives_illumination_compensated_reflectivity() {
    let settings = RtmSettings {
        imaging_condition: ImagingCondition::Normalized,
        apply_laplacian: false,
        ..RtmSettings::default()
    };
    let processor = RtmProcessor::new(settings);
    let grid = Grid::new(5, 5, 5, 1e-3, 1e-3, 1e-3).unwrap();

    let source_field = Array3::from_elem([5, 5, 5], 3.0_f64);
    let receiver_field = Array3::from_elem([5, 5, 5], 6.0_f64);

    let image = processor
        .migrate(&source_field, &receiver_field, &grid)
        .unwrap();

    // I_norm = 3*6 / (3*3) = 18/9 = 2.0 exactly (phi = 9 >> f64::EPSILON)
    assert!(
        image.iter().all(|&v| (v - 2.0).abs() < 1e-12),
        "expected 2.0 everywhere, centre = {}",
        image[[2, 2, 2]]
    );
}

/// 2nd-order Laplacian at interior point with unit spacing.
///
/// Field: centre = 6, each of 6 face-neighbours = 1.
/// Expected per axis: (1 + 1 − 2·6) / 1² = −10.
/// Total: −30.
#[test]
fn laplacian_3d_stencil_matches_analytical_value() {
    let grid = Grid::new(5, 5, 5, 1.0, 1.0, 1.0).unwrap();

    let mut field = Array3::zeros((5, 5, 5));
    field[[2, 2, 2]] = 6.0;
    field[[1, 2, 2]] = 1.0;
    field[[3, 2, 2]] = 1.0;
    field[[2, 1, 2]] = 1.0;
    field[[2, 3, 2]] = 1.0;
    field[[2, 2, 1]] = 1.0;
    field[[2, 2, 3]] = 1.0;

    let lap = RtmProcessor::compute_laplacian_3d(&field, 2, 2, 2, &grid);
    // (1+1−12) + (1+1−12) + (1+1−12) = −10 − 10 − 10 = −30
    assert!((lap + 30.0).abs() < f64::EPSILON);
}

/// Constant image filters to exactly zero everywhere (DC gain 0).
///
/// Pallas oracle criterion 1. The old `I + 0.1·ΔI` form passed DC with
/// gain 1; the corrected `-ΔI` high-pass removes it. Faces included:
/// every sample must be zero, not just the interior.
#[test]
fn laplacian_filter_constant_image_gives_zero_everywhere() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let processor = RtmProcessor::default(); // apply_laplacian: true

    let source_field = Array3::ones((8, 8, 8));
    let receiver_field = Array3::ones((8, 8, 8));

    let image = processor
        .migrate(&source_field, &receiver_field, &grid)
        .unwrap();

    assert!(
        image.iter().all(|&v| v == 0.0),
        "DC must vanish everywhere, max |v| = {}",
        image.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
    );
}

/// Same physical quadratic field at two spacings filters identically.
///
/// Pallas oracle criterion 3 (grid independence). For `f = x²` the
/// central second difference is exact, so the interior filtered value
/// must be `-2` at both `dx = 1` and `dx = 0.5` over the same `[0, 8]` m
/// extent. The old dimensional `0.1` weight scaled as `1/dx²`.
#[test]
fn laplacian_filter_quadratic_matches_at_two_spacings() {
    for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
        let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
        let mut field = Array3::zeros((n, 3, 3));
        for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
            let x = i as f64 * dx;
            *v = x * x;
            let _ = (j, k);
        }

        let mut image = field;
        RtmProcessor::apply_laplacian_filter(&mut image, &grid);

        // Interior: -d²x²/dx² = -2 exactly (FD exact on quadratics).
        assert!(
            (image[[n / 2, 1, 1]] + 2.0).abs() < 1e-12,
            "dx = {dx}: interior = {}, want -2",
            image[[n / 2, 1, 1]]
        );
    }
}

/// High-pass response: smooth content suppressed, Nyquist amplified.
///
/// Pallas oracle criterion 2. A wide Gaussian (peak 1) must shrink well
/// below its input amplitude, while a ±1 checkerboard (Nyquist mode)
/// must grow far above it. The old form did the reverse at mm spacing
/// (gain −1.2e6, sign-flipped) and ~nothing at 10 m (gain 0.988).
#[test]
fn laplacian_filter_suppresses_smooth_amplifies_nyquist() {
    let grid = Grid::new(16, 16, 16, 1.0, 1.0, 1.0).unwrap();

    let mut smooth = Array3::zeros((16, 16, 16));
    for ([i, j, k], v) in smooth.indexed_iter_mut().expect("contiguous test field") {
        let r2 = (i as f64 - 7.5).powi(2) + (j as f64 - 7.5).powi(2) + (k as f64 - 7.5).powi(2);
        *v = (-r2 / (2.0 * 3.0_f64.powi(2))).exp();
    }
    RtmProcessor::apply_laplacian_filter(&mut smooth, &grid);
    let smooth_centre = smooth[[7, 7, 7]].abs();
    assert!(
        smooth_centre < 0.5,
        "smooth Gaussian peak 1 must be suppressed, got {smooth_centre}"
    );

    let mut checker = Array3::zeros((16, 16, 16));
    for ([i, j, k], v) in checker.indexed_iter_mut().expect("contiguous test field") {
        *v = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
    }
    RtmProcessor::apply_laplacian_filter(&mut checker, &grid);
    let checker_max = checker.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        checker_max > 10.0,
        "Nyquist checkerboard must be amplified, got {checker_max}"
    );
}

/// Faces are filtered and singleton axes still propagate the filter.
///
/// Pallas oracle criterion 4. On an `(8, 1, 8)` grid with an
/// x-quadratic field the output must differ from the input (the old
/// empty `1..ny-1` loop was a bit-identical no-op): interior `-2`,
/// one-sided face `-2`, and zero contribution from the singleton
/// y axis (no panic, no NaN).
#[test]
fn laplacian_filter_covers_faces_and_singleton_axis() {
    let grid = Grid::new(8, 1, 8, 1.0, 1.0, 1.0).unwrap();
    let mut field = Array3::zeros((8, 1, 8));
    for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
        *v = (i as f64).powi(2);
        let _ = (j, k);
    }
    let input = field.clone();

    RtmProcessor::apply_laplacian_filter(&mut field, &grid);

    assert!(
        field.iter().zip(input.iter()).any(|(&a, &b)| a != b),
        "ny = 1 grid must be filtered, not a no-op"
    );
    assert!(
        (field[[4, 0, 4]] + 2.0).abs() < 1e-12,
        "interior = {}, want -2",
        field[[4, 0, 4]]
    );
    assert!(
        (field[[0, 0, 4]] + 2.0).abs() < 1e-12,
        "one-sided face = {}, want -2",
        field[[0, 0, 4]]
    );
    assert!(
        field.iter().all(|v| v.is_finite()),
        "no NaN or infinite samples"
    );
}

/// Linear fields filter to zero on faces at every spacing.
///
/// Owner review on #1690: the clamped face reduced to (f1-f0)/h^2, so
/// f=x gave 1/h on faces and diverged under refinement. The one-sided
/// second-derivative face is exact on linears: face and interior are 0
/// at both dx = 1 and dx = 0.5 over the same extent.
#[test]
fn laplacian_filter_linear_field_zero_on_faces_at_two_spacings() {
    for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
        let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
        let mut field = Array3::zeros((n, 3, 3));
        for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
            *v = i as f64 * dx;
            let _ = (j, k);
        }
        RtmProcessor::apply_laplacian_filter(&mut field, &grid);
        assert!(
            field[[0, 1, 1]].abs() < 1e-12,
            "dx = {dx}: face = {}, want 0",
            field[[0, 1, 1]]
        );
        assert!(
            field[[n - 1, 1, 1]].abs() < 1e-12,
            "dx = {dx}: far face = {}, want 0",
            field[[n - 1, 1, 1]]
        );
        assert!(
            field[[n / 2, 1, 1]].abs() < 1e-12,
            "dx = {dx}: interior = {}, want 0",
            field[[n / 2, 1, 1]]
        );
    }
}

/// Quadratic faces are spacing-independent.
///
/// For f = x^2 the true -Laplacian is -2 everywhere along x (y/z flat).
/// Both faces must give -2 at dx = 1 and dx = 0.5, matching the interior.
#[test]
fn laplacian_filter_quadratic_faces_match_interior_at_two_spacings() {
    for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
        let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
        let mut field = Array3::zeros((n, 3, 3));
        for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
            let x = i as f64 * dx;
            *v = x * x;
            let _ = (j, k);
        }
        RtmProcessor::apply_laplacian_filter(&mut field, &grid);
        assert!(
            (field[[0, 1, 1]] + 2.0).abs() < 1e-12,
            "dx = {dx}: face = {}, want -2",
            field[[0, 1, 1]]
        );
        assert!(
            (field[[n - 1, 1, 1]] + 2.0).abs() < 1e-12,
            "dx = {dx}: far face = {}, want -2",
            field[[n - 1, 1, 1]]
        );
        assert!(
            (field[[n / 2, 1, 1]] + 2.0).abs() < 1e-12,
            "dx = {dx}: interior = {}, want -2",
            field[[n / 2, 1, 1]]
        );
    }
}

/// Narrow axes below the 4-point face width contribute zero on faces.
///
/// Explicit policy for n = 2 and n = 3: no invented values, so a
/// constant field still filters to exactly zero and nothing diverges.
#[test]
fn laplacian_filter_narrow_axes_faces_contribute_zero() {
    for n in [2_usize, 3_usize] {
        let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0).unwrap();
        let field = Array3::ones((n, n, n));
        let mut image = field;
        RtmProcessor::apply_laplacian_filter(&mut image, &grid);
        assert!(
            image.iter().all(|&v| v == 0.0),
            "n = {n}: constant must stay zero, max = {}",
            image.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
        );
    }
}
