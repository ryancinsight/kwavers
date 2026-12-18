//! Truncated-SVD solver on Leto's Golub–Reinsch SVD.

use leto::{Array1, Array2, ArrayView1};

use kwavers_core::error::{KwaversError, KwaversResult};

use super::PhotoacousticLinearSolver;

impl PhotoacousticLinearSolver {
    /// Solve using truncated SVD for ill-conditioned problems.
    ///
    /// Returns the truncated pseudo-inverse solution
    /// `x = Σ_{σᵢ > τ·σ₁} (uᵢ·b / σᵢ) vᵢ` (Hansen 1987, *BIT* 27, Eq. 2.3),
    /// discarding singular values below `truncation · σ_max`.
    ///
    /// # Errors
    /// Returns `Err` when `b` does not have one entry per row of `a`, or when
    /// the SVD rejects `a` (empty, non-finite, or QR non-convergence).
    pub fn solve_truncated_svd(
        a: &Array2<f64>,
        b: ArrayView1<f64>,
        truncation: f64,
    ) -> KwaversResult<Array1<f64>> {
        let [m, n] = a.shape();
        if b.shape()[0] != m {
            return Err(KwaversError::InvalidInput(format!(
                "truncated SVD: right-hand side has {} entries, matrix has {m} rows",
                b.shape()[0]
            )));
        }
        let (u, s, v) = Self::singular_triplets(a)?;
        let threshold = truncation * s.first().copied().unwrap_or(0.0);

        let mut x = Array1::<f64>::zeros(n);
        for (i, &s_val) in s.iter().enumerate() {
            if s_val <= threshold || s_val <= 0.0 {
                // Descending order: every later value is also discarded.
                break;
            }
            let coeff = (0..m).map(|r| u[[r, i]] * b[r]).sum::<f64>() / s_val;
            for j in 0..n {
                x[j] += v[[j, i]] * coeff;
            }
        }
        Ok(x)
    }

    /// Thin SVD `A = U Σ Vᵀ` with `U` (`m × k`) and `V` (`n × k`) stored as
    /// orthonormal columns and `σ` sorted descending, `k = min(m, n)`.
    ///
    /// Delegates to [`leto_ops::svd_decompose`] (implicit-shift bidiagonal QR,
    /// Golub & Reinsch 1970), which never forms `AᵀA` and so does not square
    /// the condition number of the time-of-flight model.
    pub(super) fn singular_triplets(
        a: &Array2<f64>,
    ) -> KwaversResult<(Array2<f64>, Vec<f64>, Array2<f64>)> {
        let svd = leto_ops::svd_decompose(&a.view())?;
        Ok((
            svd.left_singular_vectors,
            svd.singular_values,
            svd.right_singular_vectors,
        ))
    }
}

#[cfg(test)]
mod tests;
