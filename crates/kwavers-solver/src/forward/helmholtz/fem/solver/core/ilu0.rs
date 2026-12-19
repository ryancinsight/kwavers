use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use std::cmp::Ordering;

pub(super) struct Ilu0Factor {
    row_ptrs: Vec<usize>,
    col_indices: Vec<usize>,
    lu_values: Vec<Complex64>,
    diag_pos: Vec<usize>,
    inv_diag: Vec<Complex64>,
}

impl Ilu0Factor {
    /// Build a zero-fill ILU(0) factorization on a sorted, duplicate-coalesced CSR copy.
    ///
    /// Uses `O(nnz + n)` storage and rejects missing, zero, or non-finite pivots.
    pub(super) fn from_csr(matrix: &CompressedSparseRowMatrix<Complex64>) -> KwaversResult<Self> {
        let n = matrix.rows;
        let (row_ptrs, col_indices, mut lu_values, diag_pos) = canonicalize_csr(matrix)?;
        let mut inv_diag = vec![Complex64::new(0.0, 0.0); n];

        for row in 0..n {
            let row_start = row_ptrs[row];
            let row_end = row_ptrs[row + 1];
            let d_pos = diag_pos[row];
            for p in row_start..d_pos {
                let k = col_indices[p];
                let factor = lu_values[p] * inv_diag[k];
                if !is_finite_complex(factor) {
                    return Err(singular_err("fem_ilu0_factorization"));
                }
                lu_values[p] = factor;

                let mut q = p + 1;
                let mut r = diag_pos[k] + 1;
                let k_end = row_ptrs[k + 1];
                while q < row_end && r < k_end {
                    match col_indices[q].cmp(&col_indices[r]) {
                        Ordering::Less => q += 1,
                        Ordering::Greater => r += 1,
                        Ordering::Equal => {
                            let updated = lu_values[q] - factor * lu_values[r];
                            if !is_finite_complex(updated) {
                                return Err(solver_failed("non-finite ILU(0) update"));
                            }
                            lu_values[q] = updated;
                            q += 1;
                            r += 1;
                        }
                    }
                }
            }
            inv_diag[row] = invert_pivot(lu_values[d_pos], "fem_ilu0_factorization")?;
        }

        Ok(Self {
            row_ptrs,
            col_indices,
            lu_values,
            diag_pos,
            inv_diag,
        })
    }

    pub(super) fn apply(&self, src: &[Complex64], dst: &mut [Complex64]) {
        let n = self.diag_pos.len();
        for i in 0..n {
            let mut sum = src[i];
            for idx in self.row_ptrs[i]..self.diag_pos[i] {
                sum -= self.lu_values[idx] * dst[self.col_indices[idx]];
            }
            dst[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = dst[i];
            for idx in (self.diag_pos[i] + 1)..self.row_ptrs[i + 1] {
                sum -= self.lu_values[idx] * dst[self.col_indices[idx]];
            }
            dst[i] = sum * self.inv_diag[i];
        }
    }
}

type CanonicalCsr = (Vec<usize>, Vec<usize>, Vec<Complex64>, Vec<usize>);

fn canonicalize_csr(matrix: &CompressedSparseRowMatrix<Complex64>) -> KwaversResult<CanonicalCsr> {
    let canonical = matrix
        .canonicalized()
        .map_err(|reason| solver_failed(&reason))?;
    if canonical.values.iter().any(|&v| !is_finite_complex(v)) {
        return Err(solver_failed("non-finite matrix entry in ILU(0)"));
    }
    let mut diag_pos = Vec::with_capacity(canonical.rows);
    for row in 0..canonical.rows {
        let range = canonical.row_pointers[row]..canonical.row_pointers[row + 1];
        let Ok(offset) = canonical.col_indices[range.clone()].binary_search(&row) else {
            return Err(singular_err("fem_ilu0_factorization"));
        };
        diag_pos.push(range.start + offset);
    }
    Ok((
        canonical.row_pointers,
        canonical.col_indices,
        canonical.values,
        diag_pos,
    ))
}

#[inline]
pub(super) fn is_finite_complex(v: Complex64) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

pub(super) fn invert_pivot(pivot: Complex64, operation: &str) -> KwaversResult<Complex64> {
    if !is_finite_complex(pivot) || pivot.norm() == 0.0 {
        return Err(singular_err(operation));
    }
    let inv = Complex64::new(1.0, 0.0) / pivot;
    if !is_finite_complex(inv) {
        return Err(singular_err(operation));
    }
    Ok(inv)
}

pub(super) fn singular_err(operation: &str) -> KwaversError {
    KwaversError::Numerical(NumericalError::SingularMatrix {
        operation: operation.to_owned(),
        condition_number: f64::INFINITY,
    })
}

pub(super) fn solver_failed(reason: &str) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: "FEM Helmholtz BiCGSTAB".to_owned(),
        reason: reason.to_owned(),
    })
}
