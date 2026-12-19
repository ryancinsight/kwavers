//! Forward-backward penalties of regularized SIRT (kwavers#1386, #1863
//! round-2 review): smoothness is a penalty with a checked step bound,
//! Tikhonov and L1 act through their proximal operators, and a regularized
//! run stops on the fixed-point residual.

use super::tests::{identity_system, regularized_sirt};
use super::{SirtConfig, SirtReconstructor, SirtResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::inverse_problems::RegularizationConfig;
use leto::{Array1, Array3};

const SHAPE: (usize, usize, usize) = (6, 6, 6);

/// The review's 6³ denoise problem: a step along x plus deterministic noise.
fn noisy_step_volume() -> Array1<f64> {
    let (_, ny, nz) = SHAPE;
    Array1::from_shape_fn(216, |[idx]| {
        let x = (idx as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
        let step = if idx / (ny * nz) < 3 { 0.0 } else { 1.0 };
        step + 0.3 * (x - x.floor() - 0.5)
    })
}

fn max_abs_difference<'a>(
    a: impl Iterator<Item = &'a f64>,
    b: impl Iterator<Item = &'a f64>,
) -> f64 {
    a.zip(b).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

fn invalid_input(result: KwaversResult<SirtResult>) -> String {
    match result {
        Err(KwaversError::InvalidInput(message)) => message,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

fn run(config: SirtConfig, b: &Array1<f64>, shape: (usize, usize, usize)) -> Array3<f64> {
    SirtReconstructor::new(config)
        .reconstruct(&identity_system(b.len()), b, shape)
        .unwrap()
        .image
}

/// With A = I the smoothness fixed point solves `(I + w·L)·x = b`, so it
/// differs from b and is smoother. Before the fix the combined gradient was
/// filtered by `(I + wΔ)`: the fixed point was the unregularized `x = b`
/// (max|x − b| = 2e-16 at w = 0.05) and the iteration diverged from
/// w ≈ 0.1 (1.9e3 at w = 0.1, 2.6e33 at w = 0.15). main's iterate filter
/// gave max|x − b| = 0.157, 0.256, 0.327 on the same problem; the penalty
/// likewise smooths more as w grows.
#[test]
fn sirt_smoothness_is_a_convergent_penalty() {
    let b = noisy_step_volume();
    let mut previous_distance = 0.0;
    for weight in [0.05, 0.1, 0.15] {
        let regularization = RegularizationConfig::none().with_smoothness(weight);
        let last = run(regularized_sirt(regularization, 301), &b, SHAPE);
        let before = run(regularized_sirt(regularization, 300), &b, SHAPE);
        let change = max_abs_difference(last.iter(), before.iter());
        assert!(change < 1e-9, "w = {weight}: successive change {change}");
        let distance = max_abs_difference(last.iter(), b.iter());
        assert!(
            distance > previous_distance + 0.02 && distance < 1.0,
            "w = {weight}: max|x − b| = {distance}"
        );
        previous_distance = distance;
        // Fixed point (I + w·L)·x = b, L the Neumann grid Laplacian.
        let (nx, ny, nz) = SHAPE;
        for ((i, j, k), &value) in (0..nx)
            .flat_map(|i| (0..ny).flat_map(move |j| (0..nz).map(move |k| (i, j, k))))
            .zip(last.iter())
        {
            let mut laplacian = 0.0;
            for (axis, len) in [(0, nx), (1, ny), (2, nz)] {
                let index = [i, j, k];
                for neighbour in [index[axis].wrapping_sub(1), index[axis] + 1] {
                    if neighbour < len {
                        let mut other = index;
                        other[axis] = neighbour;
                        laplacian += value - last[other];
                    }
                }
            }
            let data = b[(i * ny + j) * nz + k];
            assert!((weight.mul_add(laplacian, value) - data).abs() < 1e-9);
        }
    }
}

/// The forward step needs `λ·(1 + 4d·w) < 2`; `d` counts axes longer than
/// one cell, so the same weight is accepted on a 2-D grid.
#[test]
fn sirt_smoothness_rejects_weights_past_the_step_bound() {
    let regularization = RegularizationConfig::none().with_smoothness(0.25);
    let b = noisy_step_volume();
    let refused = SirtReconstructor::new(regularized_sirt(regularization, 10)).reconstruct(
        &identity_system(216),
        &b,
        SHAPE,
    );
    assert!(invalid_input(refused).contains("smoothness weight 0.25"));
    let plane = Array1::from_shape_fn(36, |[idx]| b[idx]);
    let accepted = SirtReconstructor::new(regularized_sirt(regularization, 10)).reconstruct(
        &identity_system(36),
        &plane,
        (6, 6, 1),
    );
    let accepted = accepted.unwrap();
    assert_eq!(accepted.image.shape(), [6, 6, 1]);
    assert!(accepted.image.iter().all(|value| value.is_finite()));
}

/// The Tikhonov proximal step `x/(1 + λw)` converges for any weight. The
/// explicit step `x − λ·w·x` diverged once `λ·(1 + w) ≥ 2`: x₀ = −1.1e9 at
/// w = 3.5 and −2.1e29 at w = 5 (λ = 0.5, A = I) instead of b/(1 + w).
#[test]
fn sirt_tikhonov_converges_past_the_explicit_step_bound() {
    let b = Array1::from_vec([3], vec![1.0, -2.0, 0.5]).unwrap();
    for weight in [3.5, 5.0] {
        let regularization = RegularizationConfig::none().with_tikhonov(weight);
        let image = run(regularized_sirt(regularization, 200), &b, (3, 1, 1));
        for (actual, &data) in image.iter().zip(b.iter()) {
            assert!(
                (actual - data / (1.0 + weight)).abs() < 1e-12,
                "w = {weight}: {actual} vs {data}"
            );
        }
    }
}

/// Soft-thresholding reaches the lasso solution `soft(b, w)` with exact
/// zeros (A = I). The explicit `w·sign(x)` step 2-cycled between
/// [0.267, 0.117, 1.5] and [−0.067, −0.217, 1.5].
#[test]
fn sirt_l1_reaches_exact_zeros() {
    let b = Array1::from_vec([3], vec![0.1, -0.05, 2.0]).unwrap();
    let regularization = RegularizationConfig::none().with_l1(0.5);
    let image = run(regularized_sirt(regularization, 200), &b, (3, 1, 1));
    assert_eq!(image[[0, 0, 0]], 0.0);
    assert_eq!(image[[1, 0, 0]], 0.0);
    assert!(
        (image[[2, 0, 0]] - 1.5).abs() < 1e-12,
        "{}",
        image[[2, 0, 0]]
    );
}

/// TV and L1 have no closed-form joint proximal operator, so the
/// combination is refused rather than approximated by two proxes in turn.
#[test]
fn sirt_refuses_tv_with_l1() {
    let b = Array1::from_vec([4], vec![1.0, 0.0, 1.0, 0.0]).unwrap();
    let regularization = RegularizationConfig::none().with_tv(0.1).with_l1(0.1);
    let result = SirtReconstructor::new(regularized_sirt(regularization, 10)).reconstruct(
        &identity_system(4),
        &b,
        (4, 1, 1),
    );
    assert!(invalid_input(result).contains("cannot combine TV and L1"));
}

/// With a penalty the data residual vanishes at the unregularized x = b, so
/// it is no stopping test: λ = 1, A = I, Tikhonov 0.5 stopped after one
/// iteration at b with `converged = true`. The fixed-point test reaches b/1.5.
#[test]
fn sirt_regularized_run_stops_on_the_fixed_point() {
    let b = Array1::from_vec([3], vec![-0.0951, 1.0, 2.0]).unwrap();
    let config = SirtConfig::default()
        .with_relaxation(1.0)
        .with_regularization(RegularizationConfig::none().with_tikhonov(0.5));
    let result = SirtReconstructor::new(config)
        .reconstruct(&identity_system(3), &b, (3, 1, 1))
        .unwrap();
    assert!(result.converged);
    for (actual, &data) in result.image.iter().zip(b.iter()) {
        assert!((actual - data / 1.5).abs() < 1e-12, "{actual} vs {data}");
    }
}

/// A NaN Tikhonov or L1 weight read as zero (`max(0.0)`) and a NaN TV weight
/// as inactive (`> 0.0`), so the run returned the unregularized solution;
/// every non-finite weight is now refused (#1863 review, note 7).
#[test]
fn sirt_refuses_non_finite_weights() {
    let b = Array1::from_vec([3], vec![1.0, -2.0, 0.5]).unwrap();
    let cases = [
        (
            RegularizationConfig::none().with_tikhonov(f64::NAN),
            "Tikhonov",
        ),
        (RegularizationConfig::none().with_l1(f64::NAN), "L1"),
        (RegularizationConfig::none().with_tv(f64::NAN), "TV"),
        (
            RegularizationConfig::none().with_smoothness(f64::INFINITY),
            "smoothness",
        ),
    ];
    for (regularization, name) in cases {
        let result = SirtReconstructor::new(regularized_sirt(regularization, 10)).reconstruct(
            &identity_system(3),
            &b,
            (3, 1, 1),
        );
        let message = invalid_input(result);
        assert!(
            message.contains(&format!("{name} regularization weight must be finite")),
            "{message}"
        );
    }
}

/// The TV proximal certificates reach the caller in the result (instead of
/// a `warn` per outer iteration): on the 6³ problem every step is
/// gap-certified, and a run without TV reports none.
#[test]
fn sirt_tv_reports_its_proximal_certificate() {
    let b = noisy_step_volume();
    let system = identity_system(b.len());
    let tv = SirtReconstructor::new(regularized_sirt(
        RegularizationConfig::none().with_tv(0.05),
        20,
    ))
    .reconstruct(&system, &b, SHAPE)
    .unwrap();
    let worst = tv
        .tv_worst_certificate
        .expect("TV run reports a certificate");
    assert!(
        worst.certified && worst.error_bound.is_finite(),
        "{worst:?}"
    );
    assert_eq!(tv.uncertified_tv_steps, 0);
    let smooth = SirtReconstructor::new(regularized_sirt(
        RegularizationConfig::none().with_smoothness(0.05),
        20,
    ))
    .reconstruct(&system, &b, SHAPE)
    .unwrap();
    assert!(smooth.tv_worst_certificate.is_none());
    assert_eq!(smooth.uncertified_tv_steps, 0);
}
