//! Complex BiCGSTAB iterative solver (van der Vorst 1992) over a
//! matrix-free [`ComplexOperator`].
//!
//! ## Why this lives here (for now)
//!
//! Krylov recurrences belong to Athena under the atlas SOC/SSOT rule, but
//! `athena-core`'s `KrylovBackend::Scalar: RealField` — every Athena
//! Krylov solver is real-only, and leto-ops' sparse LU is `RealScalar`-
//! only, so **no atlas solver can run a complex system today**. The dense
//! `complex_solve` this replaced was the only complex route, and it forced
//! the FEM solver to densify its sparse system (kwavers #1887). This local
//! recurrence is the interim home, written against the local
//! [`ComplexOperator`] trait so it can be lifted into Athena unchanged
//! once a complex backend exists there. The precedent is
//! `kwavers_math::linear_algebra::sparse::matfree`, which likewise keeps
//! a local operator/adapter layer over the solver library.
//!
//! ## Contract
//!
//! - Convergence is measured on the true residual: the iteration stops
//!   when `‖r‖₂ ≤ tolerance · ‖b‖₂`.
//! - Non-convergence within `max_iterations` is an error
//!   ([`NumericalError::ConvergenceFailed`]), never a silently returned
//!   unconverged vector. Breakdown (`ρ ≈ 0`, `ω ≈ 0`, or a vanishing
//!   BiCGSTAB denominator) is an error
//!   ([`NumericalError::SolverFailed`]).
//! - The optional Jacobi preconditioner is supplied as the vector of
//!   inverse diagonal entries `1/Aᵢᵢ`; the caller owns the guard for
//!   zero/missing diagonal entries.
//!
//! Reference: van der Vorst HA (1992). "Bi-CGSTAB: A Fast and Smoothly
//! Converging Variant of Bi-CG for the Solution of Nonsymmetric Linear
//! Systems." *SIAM J. Sci. Stat. Comput.* 13(2):631–644.

use super::operator::ComplexOperator;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::Complex64;

/// Outcome of a successful BiCGSTAB solve.
#[derive(Debug, Clone, Copy)]
pub(super) struct BicgstabReport {
    /// Iterations performed (one = one full BiCGSTAB sweep).
    pub iterations: usize,
    /// Final relative residual `‖r‖₂ / ‖b‖₂`.
    pub relative_residual: f64,
}

fn dot_conj(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.conj() * y)
        .sum()
}

fn norm(v: &[Complex64]) -> f64 {
    v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt()
}

fn breakdown(reason: &str) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: "BiCGSTAB".to_owned(),
        reason: reason.to_owned(),
    })
}

/// Solve `A·x = b` by preconditioned BiCGSTAB.
///
/// `jacobi` is the optional vector of inverse diagonal entries used as
/// the Jacobi preconditioner `M⁻¹`. The initial guess is zero.
/// # Errors
/// - Returns [`crate::KwaversError::Numerical`] if the precondition for a Numerical-class constraint is violated.
/// - Propagates any [`crate::KwaversError`] returned by called functions.
///
pub(super) fn solve_bicgstab(
    operator: &impl ComplexOperator,
    rhs: &[Complex64],
    jacobi: Option<&[Complex64]>,
    tolerance: f64,
    max_iterations: usize,
) -> KwaversResult<(Vec<Complex64>, BicgstabReport)> {
    let n = operator.dimension();
    debug_assert_eq!(rhs.len(), n);

    let b_norm = norm(rhs);
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    if b_norm == 0.0 {
        return Ok((
            x,
            BicgstabReport {
                iterations: 0,
                relative_residual: 0.0,
            },
        ));
    }
    let threshold = tolerance * b_norm;

    let apply_preconditioner = |v: &[Complex64], out: &mut [Complex64]| match jacobi {
        Some(inv_diag) => {
            for i in 0..n {
                out[i] = inv_diag[i] * v[i];
            }
        }
        None => out.copy_from_slice(v),
    };

    // r = b − A·x₀ = b (x₀ = 0); r̂ is the fixed shadow residual.
    let mut r = rhs.to_vec();
    let r_hat = r.clone();
    let mut p = vec![Complex64::new(0.0, 0.0); n];
    let mut v = vec![Complex64::new(0.0, 0.0); n];
    let mut p_hat = vec![Complex64::new(0.0, 0.0); n];
    let mut s_hat = vec![Complex64::new(0.0, 0.0); n];
    let mut s = vec![Complex64::new(0.0, 0.0); n];
    let mut t = vec![Complex64::new(0.0, 0.0); n];

    let mut rho_prev = Complex64::new(1.0, 0.0);
    let mut alpha = Complex64::new(1.0, 0.0);
    let mut omega = Complex64::new(1.0, 0.0);

    // Relative breakdown scale for ρ and the ⟨r̂, v⟩ denominator.
    let breakdown_eps = f64::EPSILON * b_norm;

    for iteration in 1..=max_iterations {
        let rho = dot_conj(&r_hat, &r);
        if rho.norm() <= breakdown_eps {
            return Err(breakdown("rho underflow: shadow residual orthogonal to residual"));
        }
        if iteration == 1 {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }

        apply_preconditioner(&p, &mut p_hat);
        operator.apply(&p_hat, &mut v);
        let r_hat_v = dot_conj(&r_hat, &v);
        if r_hat_v.norm() <= breakdown_eps {
            return Err(breakdown("denominator underflow: <r_hat, A p_hat> vanished"));
        }
        alpha = rho / r_hat_v;

        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let s_norm = norm(&s);
        if s_norm <= threshold {
            for i in 0..n {
                x[i] += alpha * p_hat[i];
            }
            return Ok((
                x,
                BicgstabReport {
                    iterations: iteration,
                    relative_residual: s_norm / b_norm,
                },
            ));
        }

        apply_preconditioner(&s, &mut s_hat);
        operator.apply(&s_hat, &mut t);
        let t_norm_sqr = dot_conj(&t, &t);
        if t_norm_sqr.norm() <= breakdown_eps * breakdown_eps {
            return Err(breakdown("omega underflow: A s_hat vanished"));
        }
        omega = dot_conj(&t, &s) / t_norm_sqr;
        if omega.norm() <= f64::EPSILON {
            return Err(breakdown("omega underflow: stabilisation parameter vanished"));
        }

        for i in 0..n {
            x[i] += alpha * p_hat[i] + omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        let r_norm = norm(&r);
        if r_norm <= threshold {
            return Ok((
                x,
                BicgstabReport {
                    iterations: iteration,
                    relative_residual: r_norm / b_norm,
                },
            ));
        }
        rho_prev = rho;
    }

    Err(KwaversError::Numerical(NumericalError::ConvergenceFailed {
        method: "BiCGSTAB".to_owned(),
        iterations: max_iterations,
        error: norm(&r) / b_norm,
    }))
}
