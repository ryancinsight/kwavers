//! Tests for photoacoustic image reconstruction.

use super::core::{
    compute_detector_positions, interpolate_detector_signal, universal_back_projection,
};
use eunomia::assert_relative_eq;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;
use leto::Array3;

#[test]
fn test_detector_position_computation() {
    let grid = Grid::new(32, 32, 16, 0.001, 0.001, 0.001).unwrap();
    let positions = compute_detector_positions(&grid, 64);

    assert_eq!(positions.len(), 64);

    let (nx, ny, nz) = grid.dimensions();
    for &(x, y, z) in &positions {
        assert!(x >= 0.0 && x < nx as f64);
        assert!(y >= 0.0 && y < ny as f64);
        assert!(z >= 0.0 && z < nz as f64);
    }

    let center_x = nx as f64 / 2.0;
    let center_y = ny as f64 / 2.0;
    let expected_radius = ((nx.min(ny)) as f64 / 2.0) * 0.4;

    for &(x, y, _z) in &positions {
        let radius = ((x - center_x).powi(2) + (y - center_y).powi(2)).sqrt();
        assert_relative_eq!(radius, expected_radius, epsilon = 1e-10);
    }
}

#[test]
fn test_trilinear_interpolation_at_grid_points() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let mut field = Array3::<f64>::zeros([8, 8, 4]);

    field[[2, 2, 1]] = 1.0;
    field[[3, 2, 1]] = 2.0;
    field[[2, 3, 1]] = 3.0;
    field[[3, 3, 1]] = 4.0;

    let value_2_2_1 = interpolate_detector_signal(&grid, &field, 2.0, 2.0, 1.0);
    assert_relative_eq!(value_2_2_1, 1.0, epsilon = 1e-10);

    let value_3_3_1 = interpolate_detector_signal(&grid, &field, 3.0, 3.0, 1.0);
    assert_relative_eq!(value_3_3_1, 4.0, epsilon = 1e-10);
}

#[test]
fn test_trilinear_interpolation_midpoint() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let mut field = Array3::<f64>::zeros([8, 8, 4]);

    field[[2, 2, 1]] = 1.0;
    field[[3, 2, 1]] = 2.0;
    field[[2, 3, 1]] = 3.0;
    field[[3, 3, 1]] = 4.0;
    field[[2, 2, 2]] = 5.0;
    field[[3, 2, 2]] = 6.0;
    field[[2, 3, 2]] = 7.0;
    field[[3, 3, 2]] = 8.0;

    let expected_mid = (1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0 + 8.0) / 8.0;
    let value_mid = interpolate_detector_signal(&grid, &field, 2.5, 2.5, 1.5);
    assert_relative_eq!(value_mid, expected_mid, epsilon = 1e-10);
}

#[test]
fn test_boundary_clamping() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let field = Array3::<f64>::from_elem([8, 8, 4], 1.0);

    let value_outside = interpolate_detector_signal(&grid, &field, -1.0, -1.0, -1.0);
    assert_eq!(value_outside, field[[0, 0, 0]]);

    let value_beyond = interpolate_detector_signal(&grid, &field, 10.0, 10.0, 10.0);
    assert_eq!(value_beyond, field[[7, 7, 3]]);
}

#[test]
fn test_ubp_reconstruction_basic() {
    let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();

    // The window must cover the source-to-detector arrival time
    // (3.2 mm / c ≈ 2.13 µs): with 20 samples it never did, and the old
    // reversed-time implementation only produced an image by clamping
    // out-of-window samples onto the pulse tail (issue #1370).
    let n_time = 40;
    let dt = 1e-7;
    let mut pressure_fields = Vec::with_capacity(n_time);
    let time_points: Vec<f64> = (0..n_time).map(|i| i as f64 * dt).collect();

    let source_x = 8.0 * grid.dx;
    let source_y = 8.0 * grid.dy;
    let source_z = 4.0 * grid.dz;
    let speed_of_sound = SOUND_SPEED_WATER_SIM;

    for &time in time_points.iter() {
        let mut field = Array3::<f64>::zeros([16, 16, 8]);
        for i in 0..16 {
            for j in 0..16 {
                for k in 0..8 {
                    let x = i as f64 * grid.dx;
                    let y = j as f64 * grid.dy;
                    let z = k as f64 * grid.dz;
                    let dx = x - source_x;
                    let dy = y - source_y;
                    let dz = z - source_z;
                    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                    let travel_time = distance / speed_of_sound;
                    let width = 2e-7;
                    let arg = (time - travel_time) / width;
                    let temporal = (-arg * arg).exp();
                    let amplitude = 1.0 / (distance.max(1e-6));
                    field[[i, j, k]] = amplitude * temporal;
                }
            }
        }
        pressure_fields.push(field);
    }

    let reconstructed =
        universal_back_projection(&grid, &pressure_fields, &time_points, speed_of_sound, 36)
            .unwrap();

    assert_eq!(reconstructed.shape(), [16, 16, 8]);

    let mut max_intensity = f64::NEG_INFINITY;
    let mut min_intensity = f64::INFINITY;
    for &val in reconstructed.iter() {
        max_intensity = max_intensity.max(val);
        min_intensity = min_intensity.min(val);
    }

    assert!(
        max_intensity > min_intensity,
        "Reconstructed image should not be uniform"
    );
    assert!(
        max_intensity.is_finite(),
        "Maximum intensity should be finite"
    );
    assert!(
        min_intensity.is_finite(),
        "Minimum intensity should be finite"
    );
    assert!(max_intensity > 0.0, "Maximum intensity should be positive");
}

/// Regression test for issue #1370: an off-centre point source must
/// reconstruct at its true position with the universal back-projection
/// amplitude, not at the mirror locus produced by sampling the detector
/// signals at the reversed time `T − τ`.
///
/// The synthetic source emits the exact far-field signal of a point
/// initial pressure: a spherical wave whose time profile is the
/// derivative of a Gaussian,
/// `p(r, t) = (1/R) · h(t − R/c)`, `h(τ) = d/dτ exp(−(τ/w)²)`
/// (the Kirchhoff solution for a δ-like initial pressure is proportional
/// to δ′(t − R/c); a Gaussian initial ball of width `wc` gives this
/// smoothed form). At the true source position every detector's
/// arrival-time sample then has `p_d(τ_d) = h(0)/R_d = 0` and
/// `∂p_d/∂t (τ_d) = h'(0)/R_d = −2/(w²R_d)`, so each UBP term is
/// `2p − 2τ·∂p/∂t = 4τ_d/(w²R_d) = 4/(c·w²)` — independent of the
/// detector — and the solid-angle-weighted mean is exactly `4/(c·w²)`.
/// (A plain Gaussian pulse does not have this property: applied to
/// Gaussian data the UBP derivative term amplifies late-side samples and
/// the focus degrades, which is why this test uses the physical signal.)
#[test]
fn test_ubp_off_center_point_source() {
    let grid = Grid::new(32, 32, 16, 0.001, 0.001, 0.001).unwrap();
    let speed_of_sound = SOUND_SPEED_WATER_SIM;

    // Off-centre source, in the detector plane (centre is (16, 16, 8)).
    let (src_i, src_j, src_k) = (12usize, 18usize, 8usize);
    let source = (
        src_i as f64 * grid.dx,
        src_j as f64 * grid.dy,
        src_k as f64 * grid.dz,
    );

    let n_time = 240;
    let dt = 5e-8;
    let time_points: Vec<f64> = (0..n_time).map(|i| i as f64 * dt).collect();
    // Shell thickness c·w ≈ 2.4 cells: wide enough that the trilinear
    // sampling of the shell at the detectors keeps the peak slope (the
    // amplitude anchor below) within a few percent, narrow enough to
    // localise within a cell.
    let width = 1.6e-6;

    let mut pressure_fields = Vec::with_capacity(n_time);
    for &time in &time_points {
        let mut field = Array3::<f64>::zeros([32, 32, 16]);
        for i in 0..32 {
            for j in 0..32 {
                for k in 0..16 {
                    let dx = i as f64 * grid.dx - source.0;
                    let dy = j as f64 * grid.dy - source.1;
                    let dz = k as f64 * grid.dz - source.2;
                    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                    let arg = (time - distance / speed_of_sound) / width;
                    // h(arg·w) = d/dτ exp(−(τ/w)²) at τ = arg·w.
                    let h = -2.0 * arg / width * (-arg * arg).exp();
                    field[[i, j, k]] = h / distance.max(1e-6);
                }
            }
        }
        pressure_fields.push(field);
    }

    let n_detectors = 64;
    let reconstructed = universal_back_projection(
        &grid,
        &pressure_fields,
        &time_points,
        speed_of_sound,
        n_detectors,
    )
    .unwrap();

    // (1) Position: the peak must sit at the true source, within one cell.
    let mut peak = f64::NEG_INFINITY;
    let mut peak_idx = (0usize, 0usize, 0usize);
    for i in 0..32 {
        for j in 0..32 {
            for k in 0..16 {
                let v = reconstructed[[i, j, k]];
                if v > peak {
                    peak = v;
                    peak_idx = (i, j, k);
                }
            }
        }
    }
    assert!(
        peak_idx.0.abs_diff(src_i) <= 1
            && peak_idx.1.abs_diff(src_j) <= 1
            && peak_idx.2.abs_diff(src_k) <= 1,
        "peak at {peak_idx:?}, expected within one cell of ({src_i}, {src_j}, {src_k})"
    );

    // (2) Amplitude at the source voxel vs the closed-form UBP value
    // 4/(c·w²) derived in the test doc above. The tolerance covers the
    // trilinear sampling of the 2.4-cell shell at the detectors and the
    // central-difference derivative at dt/w = 1/32.
    let expected = 4.0 / (speed_of_sound * width * width);
    let at_source = reconstructed[[src_i, src_j, src_k]];
    let rel_err = (at_source - expected).abs() / expected;
    assert!(
        rel_err <= 0.20,
        "amplitude at source {at_source}, analytic UBP expectation {expected} (rel err {rel_err:.3})"
    );

    // (3) The mirror point through the ring centre must be suppressed:
    // back-projection at the arrival time focuses at the source, not at
    // the locus cT − R_d the reversed-time sampling images.
    let mirror = reconstructed[[2 * 16 - src_i, 2 * 16 - src_j, src_k]];
    assert!(
        at_source >= 3.0 * mirror.abs(),
        "source value {at_source} should dominate mirror value {mirror}"
    );
}

#[test]
fn test_ubp_constant_field_is_uniform() {
    // A constant detector signal (p ≡ 1, ∂p/∂t = 0) back-projects under
    // UBP to the uniform value 2p = 2: the solid-angle weights normalise
    // out. (The pre-#1370 implementation returned a position-dependent
    // value here because its 1/R weights were never normalised; that
    // spatial variation was an artefact of the defect, not physics.)
    let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();

    let pressure_fields = vec![Array3::<f64>::from_elem([16, 16, 8], 1.0)];
    let time_points = vec![0.0];

    let reconstructed = universal_back_projection(
        &grid,
        &pressure_fields,
        &time_points,
        SOUND_SPEED_WATER_SIM,
        36,
    )
    .unwrap();

    for &val in reconstructed.iter() {
        assert!(val.is_finite());
        assert_relative_eq!(val, 2.0, epsilon = 1e-9);
    }
}
