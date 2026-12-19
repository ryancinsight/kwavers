use super::super::config::FemPreconditionerType;
use super::FemHelmholtzSolver;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

const BREAKDOWN_REL_TOL: f64 = 1e-30;

enum Preconditioner {
    None,
    Diagonal(Vec<Complex64>),
}

impl Preconditioner {
    fn apply(&self, src: &[Complex64], dst: &mut [Complex64]) {
        match self {
            Self::None => dst.copy_from_slice(src),
            Self::Diagonal(inv_diag) => {
                for ((out, &inp), &inv) in dst.iter_mut().zip(src.iter()).zip(inv_diag.iter()) {
                    *out = inp * inv;
                }
            }
        }
    }
}

impl FemHelmholtzSolver {
    /// Solve the assembled CSR Helmholtz system with right-preconditioned BiCGSTAB.
    pub(super) fn solve_system_sparse(&mut self) -> KwaversResult<()> {
        let n = self.validate_sparse_solve_inputs()?;
        let precond = match self.config.preconditioner {
            FemPreconditionerType::None => Preconditioner::None,
            FemPreconditionerType::Diagonal => {
                Preconditioner::Diagonal(build_diagonal_inverse(&self.system_matrix)?)
            }
            FemPreconditionerType::ILU => {
                return Err(KwaversError::FeatureNotAvailable(
                    "FEM Helmholtz ILU preconditioner requires a real sparse incomplete factorization backend".to_owned(),
                ));
            }
            FemPreconditionerType::AMG => {
                return Err(KwaversError::FeatureNotAvailable(
                    "FEM Helmholtz AMG preconditioner requires a shifted-Laplacian multigrid hierarchy for complex indefinite operators".to_owned(),
                ));
            }
        };

        let b: Vec<Complex64> = self.rhs.iter().copied().collect();
        let b_norm = vec_norm2(&b);
        if !b_norm.is_finite() {
            return Err(solver_failed("non-finite RHS norm"));
        }
        if b_norm == 0.0 {
            self.solution = Array1::zeros(n);
            return Ok(());
        }

        let x = run_bicgstab(
            &self.system_matrix,
            &b,
            b_norm,
            &precond,
            self.config.tolerance,
            self.config.max_iterations,
        )?;
        self.solution = Array1::from_vec(n, x)
            .map_err(|err| solver_failed(&format!("failed to store solution vector: {err}")))?;
        Ok(())
    }

    fn validate_sparse_solve_inputs(&self) -> KwaversResult<usize> {
        let tol = self.config.tolerance;
        if !tol.is_finite() || tol <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "FEM BiCGSTAB tolerance must be finite and positive, got {tol}"
            )));
        }
        if self.config.max_iterations == 0 {
            return Err(KwaversError::InvalidInput(
                "FEM BiCGSTAB max_iterations must be greater than zero".to_owned(),
            ));
        }

        let mat = &self.system_matrix;
        let n = mat.rows;
        if n == 0 || mat.cols != n || self.rhs.len() != n {
            return Err(KwaversError::InvalidInput(format!(
                "FEM system must be non-empty square matching RHS, got {}x{} with RHS length {}",
                mat.rows,
                mat.cols,
                self.rhs.len()
            )));
        }
        if self.rhs.iter().any(|&val| !is_finite_complex(val)) {
            return Err(KwaversError::InvalidInput(
                "FEM RHS contains non-finite values".to_owned(),
            ));
        }
        Ok(n)
    }
}

fn build_diagonal_inverse(
    matrix: &CompressedSparseRowMatrix<Complex64>,
) -> KwaversResult<Vec<Complex64>> {
    let mut inv_diag = Vec::with_capacity(matrix.rows);
    for row in 0..matrix.rows {
        let (vals, cols) = matrix.get_row(row);
        let mut diag = Complex64::new(0.0, 0.0);
        let mut found = false;
        for (&val, &col) in vals.iter().zip(cols.iter()) {
            if col == row {
                diag += val;
                found = true;
            }
        }
        if !found {
            return Err(singular_err("fem_jacobi_preconditioner"));
        }
        inv_diag.push(invert_pivot(diag, "fem_jacobi_preconditioner")?);
    }
    Ok(inv_diag)
}

fn run_bicgstab(
    matrix: &CompressedSparseRowMatrix<Complex64>,
    b: &[Complex64],
    b_norm: f64,
    precond: &Preconditioner,
    tol: f64,
    max_iters: usize,
) -> KwaversResult<Vec<Complex64>> {
    let n = b.len();
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut x = vec![zero; n];
    let mut r: Vec<Complex64> = b.iter().map(|&bi| bi / b_norm).collect();
    let r_hat = r.clone();
    let (mut p, mut v, mut s) = (vec![zero; n], vec![zero; n], vec![zero; n]);
    let (mut t, mut y, mut z) = (vec![zero; n], vec![zero; n], vec![zero; n]);
    let (mut rho_prev, mut alpha, mut omega) = (one, one, one);
    let mut last_rel_res = 1.0_f64;

    for iter in 0..max_iters {
        let rho = dot_hermitian(&r_hat, &r);
        let r_hat_norm = vec_norm2(&r_hat);
        let r_norm = vec_norm2(&r);
        if !is_finite_complex(rho) || rho.norm() <= BREAKDOWN_REL_TOL * r_hat_norm * r_norm {
            return Err(solver_failed("BiCGSTAB breakdown: vanishing rho"));
        }
        if iter == 0 {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            if !is_finite_complex(beta) {
                return Err(solver_failed("BiCGSTAB breakdown: non-finite beta"));
            }
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        precond.apply(&p, &mut y);
        spmv(matrix, &y, &mut v);
        let rv = dot_hermitian(&r_hat, &v);
        if !is_finite_complex(rv) || rv.norm() <= BREAKDOWN_REL_TOL * r_hat_norm * vec_norm2(&v) {
            return Err(solver_failed("BiCGSTAB breakdown: vanishing <r_hat, v>"));
        }
        alpha = rho / rv;
        if !is_finite_complex(alpha) {
            return Err(solver_failed("BiCGSTAB breakdown: non-finite alpha"));
        }
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let s_norm = vec_norm2(&s);
        if !s_norm.is_finite() {
            return Err(solver_failed("BiCGSTAB breakdown: non-finite s norm"));
        }
        if s_norm <= tol {
            for i in 0..n {
                x[i] = (x[i] + alpha * y[i]) * b_norm;
            }
            return Ok(x);
        }
        precond.apply(&s, &mut z);
        spmv(matrix, &z, &mut t);
        let tt = dot_hermitian(&t, &t).re;
        if !tt.is_finite() || tt <= 0.0 {
            return Err(solver_failed("BiCGSTAB breakdown: vanishing <t, t>"));
        }
        omega = dot_hermitian(&t, &s) / tt;
        if !is_finite_complex(omega) {
            return Err(solver_failed("BiCGSTAB breakdown: non-finite omega"));
        }
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        last_rel_res = vec_norm2(&r);
        if !last_rel_res.is_finite() {
            return Err(solver_failed("BiCGSTAB breakdown: non-finite residual"));
        }
        if last_rel_res <= tol {
            for xi in &mut x {
                *xi *= b_norm;
            }
            return Ok(x);
        }
        if omega.norm() <= BREAKDOWN_REL_TOL {
            return Err(solver_failed("BiCGSTAB breakdown: vanishing omega"));
        }
        rho_prev = rho;
    }

    Err(KwaversError::Numerical(NumericalError::ConvergenceFailed {
        method: "FEM Helmholtz BiCGSTAB".to_owned(),
        iterations: max_iters,
        error: last_rel_res,
    }))
}

fn spmv(matrix: &CompressedSparseRowMatrix<Complex64>, x: &[Complex64], out: &mut [Complex64]) {
    for (row, out_val) in out.iter_mut().enumerate() {
        let (vals, cols) = matrix.get_row(row);
        *out_val = vals
            .iter()
            .zip(cols.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&v, &c)| acc + v * x[c]);
    }
}

#[inline]
fn dot_hermitian(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter()
        .zip(b.iter())
        .fold(Complex64::new(0.0, 0.0), |acc, (&ai, &bi)| {
            acc + ai.conj() * bi
        })
}

fn vec_norm2(v: &[Complex64]) -> f64 {
    let mut scale = 0.0_f64;
    for &vi in v {
        let abs = vi.re.abs().max(vi.im.abs());
        if !abs.is_finite() {
            return f64::INFINITY;
        }
        scale = scale.max(abs);
    }
    if scale == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = v
        .iter()
        .map(|&vi| {
            let (re, im) = (vi.re / scale, vi.im / scale);
            re * re + im * im
        })
        .sum();
    scale * sum_sq.sqrt()
}

#[inline]
fn is_finite_complex(v: Complex64) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

fn invert_pivot(pivot: Complex64, operation: &str) -> KwaversResult<Complex64> {
    if !is_finite_complex(pivot) || pivot.norm() == 0.0 {
        return Err(singular_err(operation));
    }
    let inv = Complex64::new(1.0, 0.0) / pivot;
    if !is_finite_complex(inv) {
        return Err(singular_err(operation));
    }
    Ok(inv)
}

fn singular_err(operation: &str) -> KwaversError {
    KwaversError::Numerical(NumericalError::SingularMatrix {
        operation: operation.to_owned(),
        condition_number: f64::INFINITY,
    })
}

fn solver_failed(reason: &str) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: "FEM Helmholtz BiCGSTAB".to_owned(),
        reason: reason.to_owned(),
    })
}
