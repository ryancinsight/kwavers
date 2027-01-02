//! Singular value thresholding for the RPCA solver.
//!
//! `SVT_τ(X) = U max(Σ − τ, 0) V^H` computed through the Gram matrix on
//! the smaller side of `X` (`X^H X` or `X X^H`), whose Hermitian
//! eigendecomposition is supplied by `leto_ops::hermitian_eigen_qr`
//! (with `leto_ops::hermitian_eigen_jacobi` as the robust fallback);
//! all dense products go through `leto_ops::matmul`. Forming the Gram
//! matrix squares the condition number, so singular values below
//! roughly `sqrt(ε) · σ₁` are not resolved; the SVT operator only
//! thresholds singular values against `τ`, and components under that
//! floor are annihilated by the threshold in any case.

use eunomia::Complex64;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;
use leto_ops::{hermitian_eigen_jacobi, hermitian_eigen_qr, matmul, HermitianEigenConfig};

/// Singular value thresholding `SVT_τ(X) = U max(Σ − τ, 0) V^H`.
///
/// When `X` is tall (`rows >= cols`) the Gram matrix is `X^H X`
/// (`cols × cols`); when `X` is wide it is `X X^H` (`rows × rows`), so
/// the eigendecomposition always runs on the smaller side.
pub(super) fn singular_value_threshold(
    x: &Array2<Complex64>,
    tau: f64,
) -> KwaversResult<Array2<Complex64>> {
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    if rows >= cols {
        // Gram G = X^H X = V Σ² V^H, and
        // L = U max(Σ − τ, 0) V^H = (X · (V diag(s))) · V^H.
        let gram = symmetrized_gram(&conj_transposed(x), x)?;
        let (factors, v) = gram_shrinkage_factors(&gram, tau)?;
        gemm(&gemm(x, &scale_columns(&v, &factors))?, &conj_transposed(&v))
    } else {
        // Gram G = X X^H = U Σ² U^H, and with W = X^H U,
        // L = (U diag(s)) · W^H.
        let gram = symmetrized_gram(x, &conj_transposed(x))?;
        let (factors, u) = gram_shrinkage_factors(&gram, tau)?;
        let w = gemm(&conj_transposed(x), &u)?;
        gemm(&scale_columns(&u, &factors), &conj_transposed(&w))
    }
}

/// Shrinkage factors `s_k = max(σ_k − τ, 0) / σ_k` (zero where
/// `σ_k = 0`) for a Hermitian Gram matrix, with its eigenvector matrix.
fn gram_shrinkage_factors(
    gram: &Array2<Complex64>,
    tau: f64,
) -> KwaversResult<(Vec<f64>, Array2<Complex64>)> {
    // Scale to O(1): the eigensolver's Hermitian check and convergence
    // tolerance are absolute, while Gram entries scale with ||X||².
    let gram_norm = gram.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let scale = if gram_norm > 0.0 { gram_norm } else { 1.0 };
    let mut scaled = gram.clone();
    for value in scaled.iter_mut() {
        *value /= scale;
    }
    // QR first (fast); Jacobi as the robust fallback — the QR
    // iteration can stall on the clustered spectra that arise in
    // ADMM iterates (observed: residual 8.6e-2 after 1000 iterations
    // on an iterate Gram), where Jacobi still converges in a handful
    // of sweeps.
    let eigen = hermitian_eigen_qr(&scaled, HermitianEigenConfig::default())
        .or_else(|_| hermitian_eigen_jacobi(&scaled, HermitianEigenConfig::default()))
        .map_err(|e| {
            KwaversError::InvalidInput(format!("Gram eigendecomposition failed: {e}"))
        })?;
    let factors: Vec<f64> = eigen
        .eigenvalues
        .iter()
        .map(|lambda| {
            let sigma = (lambda.max(0.0) * scale).sqrt();
            if sigma > 0.0 {
                (sigma - tau).max(0.0) / sigma
            } else {
                0.0
            }
        })
        .collect();
    Ok((factors, eigen.eigenvectors))
}

/// `0.5 · (G + G^H)` with a real diagonal, where `G = left · right`.
///
/// The eigensolver rejects matrices whose Hermitian asymmetry exceeds
/// an absolute `1e-10`; a raw GEMM product is symmetric only to
/// rounding, so the result is mirrored exactly.
fn symmetrized_gram(
    left: &Array2<Complex64>,
    right: &Array2<Complex64>,
) -> KwaversResult<Array2<Complex64>> {
    let mut gram = gemm(left, right)?;
    let n = gram.shape()[0];
    for i in 0..n {
        gram[[i, i]] = Complex64::new(gram[[i, i]].re, 0.0);
        for j in (i + 1)..n {
            let mirrored = 0.5 * (gram[[i, j]] + gram[[j, i]].conj());
            gram[[i, j]] = mirrored;
            gram[[j, i]] = mirrored.conj();
        }
    }
    Ok(gram)
}

/// Conjugate transpose `A^H`.
fn conj_transposed(a: &Array2<Complex64>) -> Array2<Complex64> {
    let (rows, cols) = (a.shape()[0], a.shape()[1]);
    let mut out = Array2::from_elem((cols, rows), Complex64::new(0.0, 0.0));
    for i in 0..rows {
        for j in 0..cols {
            out[[j, i]] = a[[i, j]].conj();
        }
    }
    out
}

/// Dense complex product `A · B` via the atlas GEMM (`leto_ops::matmul`).
fn gemm(a: &Array2<Complex64>, b: &Array2<Complex64>) -> KwaversResult<Array2<Complex64>> {
    let (rows, cols) = (a.shape()[0], b.shape()[1]);
    let mut out = Array2::from_elem((rows, cols), Complex64::new(0.0, 0.0));
    matmul(&a.view(), &b.view(), &mut out.view_mut())
        .map_err(|e| KwaversError::InvalidInput(format!("leto-ops matmul failed: {e}")))?;
    Ok(out)
}

/// `A` with column `j` scaled by `factors[j]`.
fn scale_columns(a: &Array2<Complex64>, factors: &[f64]) -> Array2<Complex64> {
    let (rows, cols) = (a.shape()[0], a.shape()[1]);
    let mut out = a.clone();
    for j in 0..cols {
        for i in 0..rows {
            out[[i, j]] = a[[i, j]] * factors[j];
        }
    }
    out
}
