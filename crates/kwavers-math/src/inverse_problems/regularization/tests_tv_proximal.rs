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

fn uniform_noise(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            2.0 * ((state >> 11) as f64 / (1_u64 << 53) as f64) - 1.0
        })
        .collect()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |acc, (x, y)| acc.hypot(x - y))
}

/// A dual warm-started from a larger weight is infeasible for the smaller
/// one; used as is, its gap certificate is too small and the solve stopped
/// at iteration 0 "certified" at a point far from the prox (#1924 review:
/// 24×24 noise, weight 1.0 then 0.3). It must be projected onto
/// `{|p_c| ≤ w}` first (Chambolle 2004, eq. 9).
#[test]
fn warm_start_from_a_larger_weight_is_projected_before_certifying() {
    let input = uniform_noise(24 * 24, 0x5eed);
    let prox = TvProximal::new([24, 24]).unwrap();
    let mut dual = Vec::new();
    prox.apply(&input, 1.0, &mut dual).unwrap();
    let warm = prox.apply(&input, 0.3, &mut dual).unwrap();
    let cold = prox.apply(&input, 0.3, &mut Vec::new()).unwrap();
    assert!(warm.certified && cold.certified);
    let gap = distance(&warm.image, &cold.image);
    assert!(
        gap <= warm.error_bound + cold.error_bound,
        "warm start certified {:.3e} but is {gap:.3e} from the cold prox",
        warm.error_bound
    );
    assert!((warm.objective - cold.objective).abs() <= 1e-8 * cold.objective);
}

/// A dual from another grid, with entries on edges this grid lacks and
/// non-finite entries, is made feasible rather than trusted.
#[test]
fn foreign_or_nonfinite_warm_start_is_made_feasible() {
    let input = uniform_noise(5 * 6, 7);
    let frozen: Vec<bool> = (0..30).map(|i| i % 7 == 3).collect();
    let prox = TvProximal::new([5, 6])
        .unwrap()
        .with_frozen(&frozen)
        .unwrap();
    let cold = prox.apply(&input, 0.2, &mut Vec::new()).unwrap();
    let mut dual = vec![[50.0, -50.0]; 40];
    dual[4] = [f64::NAN, 1.0];
    dual[9] = [f64::INFINITY, 0.0];
    let warm = prox.apply(&input, 0.2, &mut dual).unwrap();
    assert!(warm.certified && cold.certified);
    assert!(distance(&warm.image, &cold.image) <= warm.error_bound + cold.error_bound);
    for (voxel, _) in frozen.iter().enumerate().filter(|(_, &f)| f) {
        assert_eq!(warm.image[voxel], input[voxel]);
    }
    assert_eq!(dual.len(), 30);
    assert!(dual
        .iter()
        .all(|p| p.iter().fold(0.0_f64, |a, &x| a.hypot(x)) <= 0.2 * (1.0 + 1e-12)));
}

#[test]
fn nonfinite_input_is_rejected_before_early_returns_and_frozen_skip() {
    let grid1 = TvProximal::new([1, 1]).unwrap();
    assert!(grid1.apply(&[f64::NAN], 0.5, &mut Vec::new()).is_err());

    let grid2 = TvProximal::new([2, 2]).unwrap();
    assert!(grid2
        .apply(&[f64::NAN, 0.0, 0.0, 0.0], 0.0, &mut Vec::new())
        .is_err());
    assert!(grid2
        .apply(&[f64::INFINITY; 4], 0.5, &mut Vec::new())
        .is_err());

    let frozen_grid = TvProximal::new([2, 2])
        .unwrap()
        .with_frozen(&[true, false, false, false])
        .unwrap();
    assert!(frozen_grid
        .apply(&[f64::NAN, 1.0, 2.0, 3.0], 0.5, &mut Vec::new())
        .is_err());

    let empty = TvProximal::new([0, usize::MAX, 2]).unwrap();
    assert!(empty.apply(&[], 0.5, &mut Vec::new()).is_ok());
}
