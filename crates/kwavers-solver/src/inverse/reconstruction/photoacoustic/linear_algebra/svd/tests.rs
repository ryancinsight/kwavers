//! Truncated-SVD solver: the decomposition must be a genuine SVD
//! (orthonormal `U`, `V`; descending `σ`; `A = UΣVᵀ`), so the truncated
//! pseudo-inverse `x = Σ_{σᵢ>τσ₁} (uᵢ·b/σᵢ) vᵢ` (Hansen 1987, Eq. 2.3)
//! recovers a well-conditioned system exactly.

use super::PhotoacousticLinearSolver;
use leto::{Array1, Array2};

/// A deterministic, full-column-rank 7 × 4 matrix with distinct singular values.
fn matrix() -> Array2<f64> {
    Array2::from_shape_fn([7, 4], |[i, j]| {
        let (i, j) = (i as f64, j as f64);
        (1.0 + i * 0.37 + j * 1.3).sin() + if i == j { 3.0 - j } else { 0.0 }
    })
}

#[test]
fn singular_vectors_are_orthonormal_with_descending_values() {
    let a = matrix();
    let [m, n] = a.shape();
    let (u, s, v) = PhotoacousticLinearSolver::singular_triplets(&a).unwrap();
    let k = s.len();
    assert_eq!(k, m.min(n));
    assert!(
        s.windows(2).all(|w| w[0] >= w[1]),
        "σ not descending: {s:?}"
    );
    assert!(s[k - 1] > 1e-3, "matrix is full rank: {s:?}");
    for p in 0..k {
        for q in 0..k {
            let uu: f64 = (0..m).map(|r| u[[r, p]] * u[[r, q]]).sum();
            let vv: f64 = (0..n).map(|r| v[[r, p]] * v[[r, q]]).sum();
            let identity = if p == q { 1.0 } else { 0.0 };
            assert!((uu - identity).abs() < 1e-10, "UᵀU[{p},{q}] = {uu}");
            assert!((vv - identity).abs() < 1e-10, "VᵀV[{p},{q}] = {vv}");
        }
    }
    for r in 0..m {
        for c in 0..n {
            let usv: f64 = (0..k).map(|i| u[[r, i]] * s[i] * v[[c, i]]).sum();
            assert!((usv - a[[r, c]]).abs() < 1e-10, "UΣVᵀ ≠ A at [{r},{c}]");
        }
    }
}

#[test]
fn truncated_svd_inverts_a_well_conditioned_system() {
    let a = matrix();
    let x_true = [1.0, -2.0, 0.5, 3.0];
    let b = Array1::from_shape_fn([7], |[r]| (0..4).map(|c| a[[r, c]] * x_true[c]).sum());
    let x = PhotoacousticLinearSolver::solve_truncated_svd(&a, b.view(), 1e-8).unwrap();
    for c in 0..4 {
        assert!((x[c] - x_true[c]).abs() < 1e-10, "x = {x:?}");
    }
}
