//! Dense reference TV adapter, used only by the standalone TV solver
//! regressions, including signed arbitrary linear systems. Production PA
//! uses the sparse adapter.

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, Array2, ArrayView1};

use super::super::super::report::PhotoacousticSolveReport;
use super::super::PhotoacousticLinearSolver;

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
                let (ata, atb, lipschitz) = if identity {
                    // A dense dot starts at +0; keep its treatment of a signed zero RHS.
                    (None, Array1::from_shape_fn([n], |[j]| 0.0 + b[j]), 1.0)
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
                    (Some(ata), atb, lipschitz)
                };
                Ok((
                    atb,
                    lipschitz,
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
                ))
            },
        )
    }
}
