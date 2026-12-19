//! Dense reference TV adapter, used only by the standalone TV solver
//! regressions, including signed arbitrary linear systems. Production PA
//! uses the sparse data term.

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, Array2, ArrayView1};

use super::super::super::report::PhotoacousticSolveReport;
use super::super::PhotoacousticLinearSolver;
use super::data_term::DataTerm;

impl PhotoacousticLinearSolver {
    pub(crate) fn solve_tv_regularized(
        &self,
        a: &Array2<f64>,
        b: ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
    ) -> KwaversResult<(Array1<f64>, PhotoacousticSolveReport)> {
        let [m, n] = a.shape();
        self.solve_tv_impl(
            [m, n],
            &b,
            lambda,
            shape,
            || a.iter().all(|&value| value == 0.0),
            || {
                let b = &b;
                // Identity sensing has exactly unit curvature. Recognize it by logical
                // coordinates without materializing the dense identity normal matrix.
                let identity = m == n
                    && (0..n).all(|row| {
                        (0..n).all(|col| a[[row, col]].to_bits() == f64::from(row == col).to_bits())
                    });
                let abs_atb = Array1::from_shape_fn([n], |[j]| {
                    (0..m).map(|i| (a[[i, j]] * b[i]).abs()).sum()
                });
                let (ata, atb, lipschitz, terms) = if identity {
                    // A dense dot starts at +0; keep its treatment of a signed zero RHS.
                    // `0 + b` and `0 + x` are exact, so no rounding bound applies.
                    (None, Array1::from_shape_fn([n], |[j]| 0.0 + b[j]), 1.0, 0)
                } else {
                    let at = a.transpose([1, 0]).expect("invariant: TV transpose valid");
                    let mut ata = Array2::<f64>::zeros((n, n));
                    leto_ops::matmul(&at, &a.view(), &mut ata.view_mut())
                        .expect("invariant: TV AᵀA conforms");
                    let mut atb = Array1::<f64>::zeros(n);
                    leto_ops::matvec(&at, b, &mut atb.view_mut())
                        .expect("invariant: TV Aᵀb conforms");

                    // H = AᵀA is symmetric: λ_max(H) ≤ ‖H‖∞, also on nonconstant modes.
                    let mut lipschitz = 0.0_f64;
                    for row in 0..n {
                        let sum = (0..n).map(|col| ata[[row, col]].abs()).sum::<f64>();
                        if !sum.is_finite() || !atb[row].is_finite() {
                            return Err(KwaversError::InvalidInput(
                                "TV normal equations must be finite".to_owned(),
                            ));
                        }
                        lipschitz = lipschitz.max(sum);
                    }
                    // AᵀA and Aᵀb sum m products; AᵀA·x sums n.
                    (Some(ata), atb, lipschitz, m.max(n))
                };
                let mut abs_projected = vec![0.0; m];
                Ok(DataTerm::new(
                    [atb, abs_atb],
                    lipschitz,
                    terms,
                    move |x: &Array1<f64>, gradient: &mut Array1<f64>| {
                        if let Some(ata) = &ata {
                            leto_ops::matvec(&ata.view(), &x.view(), &mut gradient.view_mut())
                                .expect("invariant: TV AᵀA·x conforms");
                        } else {
                            for (value, &source) in gradient.iter_mut().zip(x.iter()) {
                                *value = 0.0 + source;
                            }
                        }
                    },
                    move |v: &Array1<f64>, out: &mut Array1<f64>| {
                        for (i, value) in abs_projected.iter_mut().enumerate() {
                            *value = (0..n).map(|j| a[[i, j]].abs() * v[j]).sum();
                        }
                        for (j, value) in out.iter_mut().enumerate() {
                            *value = (0..m).map(|i| a[[i, j]].abs() * abs_projected[i]).sum();
                        }
                    },
                ))
            },
        )
    }
}
