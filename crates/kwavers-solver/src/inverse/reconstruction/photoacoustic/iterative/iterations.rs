//! Sparse SIRT, ART, OSEM sweeps and rank-generic smoothness regularization.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_math::inverse_problems::GridGraph;
use leto::Array1;

use super::super::time_of_flight::SparseTof;
use super::{IterativeAlgorithm, IterativeMethods};

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(format!("photoacoustic iteration: {message}"))
}

fn finite(values: &Array1<f64>) -> KwaversResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("nonfinite iterate or normalization"));
    }
    Ok(())
}

/// Reusable iteration buffers, sized by measurements or voxels, not by the
/// product of those dimensions. Only one algorithm's workspace is allocated.
pub(super) enum IterationWorkspace {
    Sirt {
        row_sum: Array1<f64>,
        column_sum: Array1<f64>,
        residual: Array1<f64>,
        correction: Array1<f64>,
    },
    Art {
        column_count: usize,
        /// Scale each row before squaring to avoid tiny/huge amplitude norms.
        normalizers: Vec<(f64, f64)>,
    },
    Osem {
        sensors: usize,
        subsets: usize,
        observable: Vec<bool>,
        sensitivity: Array1<f64>,
        correction: Array1<f64>,
    },
}

impl IterationWorkspace {
    pub(super) fn new(
        algorithm: &IterativeAlgorithm,
        a: &SparseTof,
        y: &Array1<f64>,
        sensors: usize,
    ) -> KwaversResult<Self> {
        let [rows, columns] = a.shape();
        if y.len() != rows {
            return Err(invalid("measurement count differs from operator rows"));
        }
        finite(y)?;
        match algorithm {
            IterativeAlgorithm::SIRT => {
                // SIRT uses the nonnegative spherical projection. Both row
                // and column sums are computed once, not once per sweep.
                let mut row_sum = Array1::<f64>::zeros(rows);
                let mut column_sum = Array1::<f64>::zeros(columns);
                for row in 0..rows {
                    for (col, weight) in a.row(row) {
                        row_sum[row] += weight;
                        column_sum[col] += weight;
                    }
                }
                finite(&row_sum)?;
                finite(&column_sum)?;
                Ok(Self::Sirt {
                    row_sum,
                    column_sum,
                    residual: Array1::zeros(rows),
                    correction: Array1::zeros(columns),
                })
            }
            IterativeAlgorithm::ART => {
                let normalizers = (0..rows)
                    .map(|row| {
                        let scale = a
                            .row(row)
                            .map(|(_, weight)| weight.abs())
                            .fold(0.0_f64, f64::max);
                        let norm = if scale > 0.0 {
                            a.row(row)
                                .map(|(_, weight)| (weight / scale).powi(2))
                                .sum::<f64>()
                        } else {
                            0.0
                        };
                        (scale, norm)
                    })
                    .collect();
                Ok(Self::Art {
                    column_count: columns,
                    normalizers,
                })
            }
            IterativeAlgorithm::OSEM { subsets } => {
                if *subsets == 0 || *subsets > sensors || rows % sensors != 0 {
                    return Err(invalid(
                        "OSEM requires one to n_sensors complete-trace subsets",
                    ));
                }
                let mut observable = vec![false; columns];
                for row in 0..rows {
                    let mut supported = false;
                    for (col, weight) in a.row(row) {
                        if weight > 0.0 {
                            observable[col] = true;
                            supported = true;
                        }
                    }
                    if supported && y[row] < 0.0 {
                        return Err(invalid("OSEM requires nonnegative integrated measurements"));
                    }
                }
                Ok(Self::Osem {
                    sensors,
                    subsets: *subsets,
                    observable,
                    sensitivity: Array1::zeros(columns),
                    correction: Array1::zeros(columns),
                })
            }
        }
    }

    pub(super) fn initial_estimate(&self) -> Array1<f64> {
        match self {
            Self::Sirt { column_sum, .. } => Array1::zeros(column_sum.len()),
            Self::Art { column_count, .. } => Array1::zeros(*column_count),
            // EM needs a strictly positive initial estimate at observable
            // voxels. Do not invent a baseline for unobservable voxels.
            Self::Osem { observable, .. } => {
                Array1::from_shape_fn(
                    [observable.len()],
                    |[col]| if observable[col] { 1.0 } else { 0.0 },
                )
            }
        }
    }

    pub(super) fn step(
        &mut self,
        a: &SparseTof,
        x: &mut Array1<f64>,
        y: &Array1<f64>,
        relaxation: f64,
    ) -> KwaversResult<()> {
        match self {
            // x <- x + lambda * C^-1 A^T R^-1 (y - Ax),
            // R_ii = sum_j A_ij, C_jj = sum_i A_ij. Unsupported rows and
            // columns have zero inverse sensitivity, rather than an epsilon.
            Self::Sirt {
                row_sum,
                column_sum,
                residual,
                correction,
            } => {
                a.forward(x, residual);
                for row in 0..row_sum.len() {
                    residual[row] = if row_sum[row] > 0.0 {
                        (y[row] - residual[row]) / row_sum[row]
                    } else {
                        0.0
                    };
                }
                finite(residual)?;
                a.transpose(residual, correction);
                for col in 0..column_sum.len() {
                    if column_sum[col] > 0.0 {
                        x[col] += relaxation * (correction[col] / column_sum[col]);
                    }
                }
            }
            // Sequential Kaczmarz projections in time-major row order.
            // Algebraically the denominator is ||a_i||^2; working with a
            // scaled row avoids underflow for small physical amplitudes.
            Self::Art { normalizers, .. } => {
                for (row, &(scale, norm_sq)) in normalizers.iter().enumerate() {
                    if norm_sq > 0.0 {
                        let prediction = a
                            .row(row)
                            .map(|(col, weight)| (weight / scale) * x[col])
                            .sum::<f64>();
                        let update = relaxation * ((y[row] / scale - prediction) / norm_sq);
                        if !update.is_finite() {
                            return Err(invalid("nonfinite ART update"));
                        }
                        for (col, weight) in a.row(row) {
                            x[col] += update * (weight / scale);
                        }
                    }
                }
            }
            // A_s contains every time sample of sensors s, s+subsets, ...
            // in row order. Each subset has its own column sensitivities
            // and is projected from the preceding subset's updated image.
            Self::Osem {
                sensors,
                subsets,
                sensitivity,
                correction,
                ..
            } => {
                let n_time = a.shape()[0] / *sensors;
                for subset in 0..*subsets {
                    for value in sensitivity.iter_mut().chain(correction.iter_mut()) {
                        *value = 0.0;
                    }
                    for time in 0..n_time {
                        for sensor in (subset..*sensors).step_by(*subsets) {
                            let row = time * *sensors + sensor;
                            let mut supported = false;
                            let mut prediction = 0.0;
                            for (col, weight) in a.row(row) {
                                sensitivity[col] += weight;
                                supported |= weight > 0.0;
                                prediction += weight * x[col];
                            }
                            // No model support: measurements here cannot
                            // inform any voxel, so explicitly exclude them
                            // from the EM likelihood (including nonzero data).
                            if !supported {
                                continue;
                            }
                            if !prediction.is_finite() || prediction < 0.0 {
                                return Err(invalid("invalid OSEM forward prediction"));
                            }
                            let ratio = if prediction > 0.0 {
                                y[row] / prediction
                            } else if y[row] == 0.0 {
                                0.0
                            } else {
                                return Err(invalid(
                                    "positive OSEM measurement has zero supported prediction",
                                ));
                            };
                            if !ratio.is_finite() {
                                return Err(invalid("nonfinite OSEM measurement ratio"));
                            }
                            for (col, weight) in a.row(row) {
                                correction[col] += weight * ratio;
                            }
                        }
                    }
                    finite(sensitivity)?;
                    finite(correction)?;
                    for col in 0..x.len() {
                        if sensitivity[col] > 0.0 {
                            x[col] *= correction[col] / sensitivity[col];
                        }
                    }
                    finite(x)?;
                }
            }
        }
        finite(x)
    }
}

/// The smoothness step's voxel-unit grid graph and gradient scratch, built
/// once per reconstruction and reused by every sweep.
pub(super) struct Smoothing {
    graph: GridGraph<3>,
    gradient: Vec<f64>,
}

impl Smoothing {
    /// # Errors
    /// Returns `Err` if the grid's voxel count overflows `usize`.
    pub(super) fn new(grid: &Grid) -> KwaversResult<Self> {
        let (nx, ny, nz) = grid.dimensions();
        let graph = GridGraph::unit([nx, ny, nz])?;
        let gradient = vec![0.0; graph.len()];
        Ok(Self { graph, gradient })
    }
}

impl IterativeMethods {
    /// Smoothness descent step on the shared kwavers-math grid graph in voxel
    /// units: x <- x - weight * D^T D x. The weight is a dimensionless
    /// relaxation of the image (stable for weight * 4d <= 2, d the axes
    /// longer than one cell), so the graph keeps unit spacing rather than the
    /// grid's metres. Singleton axes contribute no differences. Signed
    /// SIRT/ART images remain signed; OSEM applies the nonnegative constraint
    /// after smoothing.
    pub(super) fn apply_regularization(
        &self,
        x: &mut Array1<f64>,
        smoothing: &mut Smoothing,
    ) -> KwaversResult<()> {
        if self.regularization_parameter == 0.0 {
            return Ok(());
        }
        let Smoothing { graph, gradient } = smoothing;
        let values = match x.as_slice_mut() {
            Some(values) if values.len() == graph.len() => values,
            _ => return Err(invalid("solution length does not match the grid")),
        };
        gradient.fill(0.0);
        graph.add_smoothness_gradient(gradient, values, self.regularization_parameter);
        for (value, &derivative) in values.iter_mut().zip(gradient.iter()) {
            *value -= derivative;
        }
        // Validate before the positivity projection so NaN cannot disappear.
        finite(x)?;
        if matches!(self.algorithm, IterativeAlgorithm::OSEM { .. }) {
            for value in x.iter_mut() {
                *value = value.max(0.0);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
