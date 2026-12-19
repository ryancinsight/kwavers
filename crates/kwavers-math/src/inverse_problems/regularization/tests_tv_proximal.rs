//! The dimension-generic TV proximal operator against closed-form ROF
//! solutions (kwavers#1869).
//!
//! For a unit step of `n` cells on each side, `prox_{λ·TV}` keeps two
//! plateaus that each move `λ/n` toward the other while `λ < n/2`, and is
//! flat at ½ beyond (Strong & Chan 2003, *Inverse Problems* 19:S165, §3:
//! TV denoising shrinks a jump by the perimeter-to-area ratio times `λ`).
//! A grid that is constant across the step direction has the same
//! solution on every line, by convexity and symmetry.

use super::TvProximal;

fn unit_step(len: usize, axis_index: impl Fn(usize) -> usize) -> Vec<f64> {
    (0..len)
        .map(|i| f64::from(u8::from(axis_index(i) >= 1)))
        .collect()
}

fn assert_plateaus(image: &[f64], high: &[bool], low_value: f64, tolerance: f64) {
    for (&value, &is_high) in image.iter().zip(high) {
        let expected = if is_high { 1.0 - low_value } else { low_value };
        assert!(
            (value - expected).abs() <= tolerance,
            "plateau {expected}, got {value} in {image:?}"
        );
    }
}

#[test]
fn one_dimensional_step_moves_each_plateau_by_weight_over_length() {
    let input: Vec<f64> = (0..16).map(|i| f64::from(u8::from(i >= 8))).collect();
    let prox = TvProximal::new([16]).unwrap();
    let solution = prox.apply(&input, 2.0, &mut Vec::new()).unwrap();
    assert!(solution.certified, "{solution:?}");
    let high: Vec<bool> = input.iter().map(|&v| v > 0.5).collect();
    assert_plateaus(&solution.image, &high, 2.0 / 8.0, 1e-6);
    // Exact objective: ½·16·(1/4)² + 2·(1/2) = 1.5.
    assert!(
        (solution.objective - 1.5).abs() < 1e-9,
        "{}",
        solution.objective
    );
    assert!(solution.error_bound <= 1e-4);
}

#[test]
fn one_dimensional_long_step_is_flat() {
    let input: Vec<f64> = (0..128).map(|i| f64::from(u8::from(i >= 64))).collect();
    let solution = TvProximal::new([128])
        .unwrap()
        .apply(&input, 32.0, &mut Vec::new())
        .unwrap();
    assert!(solution.image.iter().all(|x| (x - 0.5).abs() < 1e-4));
    assert!((solution.objective - 16.0).abs() < 1e-6);
}

#[test]
fn two_dimensional_step_is_the_line_solution_on_every_row() {
    // Row-major [8, 6]: the step runs along axis 0 (x), constant along y.
    let shape = [8, 6];
    let input = unit_step(48, |i| (i / 6) / 4);
    let solution = TvProximal::new(shape)
        .unwrap()
        .apply(&input, 1.0, &mut Vec::new())
        .unwrap();
    assert!(solution.certified);
    let high: Vec<bool> = input.iter().map(|&v| v > 0.5).collect();
    assert_plateaus(&solution.image, &high, 1.0 / 4.0, 1e-5);
}

/// A step across z: a per-slice (in-plane) TV leaves it untouched; the
/// isotropic 3-D prox must shrink it exactly like the 1-D solution.
#[test]
fn three_dimensional_step_across_slices_is_regularized() {
    let shape = [3, 4, 10];
    let input = unit_step(120, |i| (i % 10) / 5);
    let solution = TvProximal::new(shape)
        .unwrap()
        .apply(&input, 1.5, &mut Vec::new())
        .unwrap();
    assert!(solution.certified);
    let high: Vec<bool> = input.iter().map(|&v| v > 0.5).collect();
    assert_plateaus(&solution.image, &high, 1.5 / 5.0, 1e-5);
}

#[test]
fn constant_input_and_zero_weight_are_identities() {
    let prox = TvProximal::new([4, 5]).unwrap();
    let constant = vec![2.5; 20];
    let solution = prox.apply(&constant, 3.0, &mut Vec::new()).unwrap();
    assert_eq!(solution.image, constant);
    assert!(solution.certified);
    let ramp: Vec<f64> = (0..20).map(f64::from).collect();
    let mut dual = vec![[1.0, 1.0]; 3];
    let solution = prox.apply(&ramp, 0.0, &mut dual).unwrap();
    assert_eq!(solution.image, ramp);
    assert!(dual.is_empty());
}

/// Frozen voxels stay exact and split the grid: each free segment is
/// denoised alone (no smearing of the 5.0 boundary value).
#[test]
fn frozen_voxels_are_fixed_and_decouple_their_neighbours() {
    let input = [0.0, 1.0, 5.0, 0.0, 1.0];
    let frozen = [false, false, true, false, false];
    let prox = TvProximal::new([5]).unwrap().with_frozen(&frozen).unwrap();
    let solution = prox.apply(&input, 0.25, &mut Vec::new()).unwrap();
    assert!(solution.certified);
    assert_eq!(solution.image[2], 5.0);
    for (actual, expected) in solution.image.iter().zip([0.25, 0.75, 5.0, 0.25, 0.75]) {
        assert!((actual - expected).abs() < 1e-6, "{:?}", solution.image);
    }
    assert!(TvProximal::new([5]).unwrap().with_frozen(&[true]).is_err());
}

/// An iteration cap that stops the solve early is reported, not hidden.
#[test]
fn early_stop_is_reported_uncertified_with_a_finite_bound() {
    let shape = [24, 24, 4];
    let input: Vec<f64> = (0..24 * 24 * 4)
        .map(|i| ((i * 7919) % 101) as f64 / 101.0)
        .collect();
    let prox = TvProximal::new(shape).unwrap();
    let capped = prox
        .clone()
        .with_max_iterations(3)
        .apply(&input, 0.3, &mut Vec::new())
        .unwrap();
    assert!(!capped.certified);
    assert_eq!(capped.iterations, 3);
    assert!(capped.error_bound.is_finite() && capped.error_bound > 0.0);
    let solved = prox
        .with_relative_gap(1e-6)
        .unwrap()
        .apply(&input, 0.3, &mut Vec::new())
        .unwrap();
    assert!(solved.certified, "{} iterations", solved.iterations);
    assert!(solved.objective <= capped.objective);
    // The certified distance bound covers the capped iterate's error.
    let distance = capped
        .image
        .iter()
        .zip(&solved.image)
        .fold(0.0_f64, |acc, (a, b)| acc.hypot(a - b));
    assert!(distance <= capped.error_bound + solved.error_bound);
}

#[test]
fn invalid_inputs_are_rejected() {
    let prox = TvProximal::new([3, 3]).unwrap();
    assert!(prox.apply(&[0.0; 8], 1.0, &mut Vec::new()).is_err());
    assert!(prox.apply(&[0.0; 9], -1.0, &mut Vec::new()).is_err());
    assert!(prox.apply(&[0.0; 9], f64::NAN, &mut Vec::new()).is_err());
    let mut bad = [0.0; 9];
    bad[4] = f64::INFINITY;
    assert!(prox.apply(&bad, 1.0, &mut Vec::new()).is_err());
    assert!(prox.with_relative_gap(-1.0).is_err());
}
