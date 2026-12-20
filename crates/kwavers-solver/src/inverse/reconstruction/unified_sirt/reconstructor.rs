//! `SirtReconstructor` — unified SIRT/ART iterative reconstruction.
//!
//! All algorithms solve the linear inverse problem: minimise `‖Ax − b‖²`
//! where A is the system matrix, x is the image, and b is the sensor data.
//!
//! # References
//! - Natterer, F., & Wübbeling, F. (2001). *Mathematical Methods in Image Reconstruction*
//! - Kaczmarz, S. (1937). "Angenäherte Auflösung von Systemen linearer Gleichungen"
//! - Hudson, H. M., & Larkin, R. S. (1994). "Accelerated image reconstruction using ordered subsets"

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::inverse_problems::GridGraph;
use leto::{Array1, Array2, Array3};
use log::debug;

use super::config::{SirtAlgorithm, SirtConfig, SirtResult};
use super::regularized::SirtTvProx;

/// Unified iterative reconstructor for SIRT, ART, and OSEM.
#[derive(Debug)]
pub struct SirtReconstructor {
    pub(super) config: SirtConfig,
}

impl SirtReconstructor {
    /// Create a new reconstructor with the given configuration.
    #[must_use]
    pub fn new(config: SirtConfig) -> Self {
        Self { config }
    }

    /// Reconstruct an image from sensor data.
    ///
    /// # Arguments
    /// - `system_matrix` — Forward problem matrix A (m × n).
    /// - `sensor_data` — Measured data b (m).
    /// - `grid_size` — 3D grid dimensions `(nx, ny, nz)` where n = nx·ny·nz.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    pub fn reconstruct(
        &self,
        system_matrix: &Array2<f64>,
        sensor_data: &Array1<f64>,
        grid_size: (usize, usize, usize),
    ) -> KwaversResult<SirtResult> {
        let start_time = std::time::Instant::now();

        let [m, n] = system_matrix.shape();
        assert_eq!(n, grid_size.0 * grid_size.1 * grid_size.2);
        assert_eq!(m, (sensor_data.len()));

        if (self.config.algorithm == SirtAlgorithm::Sirt || self.config.regularization.is_active())
            && (!self.config.relaxation_factor.is_finite()
                || self.config.relaxation_factor <= 0.0
                || self.config.relaxation_factor > 1.0
                || sensor_data.iter().any(|value| !value.is_finite()))
        {
            return Err(KwaversError::InvalidInput(
                "SIRT and regularized ART require finite data and relaxation in (0, 1]".to_owned(),
            ));
        }

        let mut x = Array1::zeros(n);
        let mut residual_history = Vec::new();

        let is_sirt = self.config.algorithm == SirtAlgorithm::Sirt;
        let row_norms = if is_sirt {
            Self::compute_sirt_weights(system_matrix, 0)?
        } else {
            Self::compute_row_norms(system_matrix)
        };
        let col_norms = if is_sirt {
            Self::compute_sirt_weights(system_matrix, 1)?
        } else {
            Array1::zeros(0)
        };
        let observed_data_norm = if is_sirt {
            sensor_data
                .iter()
                .zip(row_norms.iter())
                .filter(|&(_, &weight)| weight > 0.0)
                .fold(0.0_f64, |norm, (&value, _)| norm.hypot(value))
        } else {
            0.0
        };
        let mut previous_observed_norm: Option<f64> = None;
        // Before `is_active`: a NaN weight reads as inactive.
        self.config.regularization.validate()?;
        let regularized = self.config.regularization.is_active();
        if regularized {
            Self::validate_regularization(
                &self.config.regularization,
                self.config.relaxation_factor,
                grid_size,
            )?;
        }
        let mut tv = (regularized && self.config.regularization.tv_weight > 0.0)
            .then(|| SirtTvProx::new(grid_size))
            .transpose()?;
        let finish = |x: &Array1<f64>,
                      iterations: usize,
                      final_residual: f64,
                      residual_history: Vec<f64>,
                      converged: bool,
                      tv: Option<&SirtTvProx>| {
            let (tv_worst_certificate, uncertified_tv_steps) =
                tv.map_or((None, 0), SirtTvProx::summary);
            SirtResult {
                image: Self::reshape_to_3d(x, grid_size),
                iterations,
                final_residual,
                residual_history,
                converged,
                computation_time: start_time.elapsed().as_secs_f64(),
                tv_worst_certificate,
                uncertified_tv_steps,
            }
        };
        // Voxel-unit differences: the SIRT step λ is dimensionless and each
        // weight is relative to the preconditioned data term (see the config).
        let smoothness = GridGraph::unit([grid_size.0, grid_size.1, grid_size.2])?;

        for iteration in 0..self.config.max_iterations {
            let previous = regularized.then(|| x.clone());
            match self.config.algorithm {
                SirtAlgorithm::Sirt => {
                    x = self.sirt_iteration(
                        system_matrix,
                        &x,
                        sensor_data,
                        &row_norms,
                        &col_norms,
                    )?;
                }
                SirtAlgorithm::Art => {
                    self.art_iteration(system_matrix, &mut x, sensor_data, &row_norms)?;
                }
            }

            let fixed_point = match previous {
                Some(previous) => {
                    x =
                        self.regularized_step(&smoothness, &previous, &x, grid_size, tv.as_mut())?;
                    Some(self.fixed_point_converged(&previous, &x)?)
                }
                None => None,
            };

            let mut ax = Array1::<f64>::zeros(m);
            leto_ops::matvec(&system_matrix.view(), &x.view(), &mut ax.view_mut())
                .expect("invariant: system matrix columns match model length");
            let residual = &ax - sensor_data;
            let residual_norm = residual.iter().fold(0.0_f64, |norm, &r| norm.hypot(r));
            residual_history.push(residual_norm);

            if self.config.verbose {
                debug!(
                    "Iteration {}: residual = {:.6e}",
                    iteration + 1,
                    residual_norm
                );
            }

            if let Some(converged) = fixed_point {
                if converged {
                    return Ok(finish(
                        &x,
                        iteration + 1,
                        residual_norm,
                        residual_history,
                        converged,
                        tv.as_ref(),
                    ));
                }
            } else if is_sirt {
                let observed_norm = residual
                    .iter()
                    .zip(row_norms.iter())
                    .filter(|&(_, &weight)| weight > 0.0)
                    .fold(0.0_f64, |norm, (&value, _)| norm.hypot(value));
                if !observed_norm.is_finite() || !residual_norm.is_finite() {
                    return Err(KwaversError::InvalidInput(
                        "SIRT residual is not representable".to_owned(),
                    ));
                }
                let converged = observed_norm == 0.0
                    || (observed_data_norm > 0.0
                        && observed_norm / observed_data_norm <= self.config.tolerance);
                let stagnated = previous_observed_norm.is_some_and(|previous| {
                    previous > 0.0
                        && (observed_norm / previous - 1.0).abs() < self.config.min_relative_change
                });
                if converged || stagnated {
                    return Ok(finish(
                        &x,
                        iteration + 1,
                        residual_norm,
                        residual_history,
                        converged,
                        tv.as_ref(),
                    ));
                }
                previous_observed_norm = Some(observed_norm);
            } else if iteration > 0 {
                let rel_change = (residual_history[iteration] - residual_history[iteration - 1])
                    .abs()
                    / (residual_history[iteration - 1] + 1e-12);

                if rel_change < self.config.min_relative_change
                    || residual_norm < self.config.tolerance
                {
                    if self.config.verbose {
                        debug!("Converged after {} iterations", iteration + 1);
                    }
                    return Ok(finish(
                        &x,
                        iteration + 1,
                        residual_norm,
                        residual_history,
                        true,
                        tv.as_ref(),
                    ));
                }
            }
        }

        let final_residual = residual_history.last().copied().unwrap_or(0.0);
        Ok(finish(
            &x,
            self.config.max_iterations,
            final_residual,
            residual_history,
            false,
            tv.as_ref(),
        ))
    }

    // ==================== Algorithm Implementations ====================

    /// SIRT iteration: `x^(k+1) = x^(k) + λ·C·A^T·R·(b − A·x^(k))`.
    /// The diagonal R and C are reciprocal absolute row and column sums.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn sirt_iteration(
        &self,
        a: &Array2<f64>,
        x: &Array1<f64>,
        b: &Array1<f64>,
        row_norms: &Array1<f64>,
        col_norms: &Array1<f64>,
    ) -> KwaversResult<Array1<f64>> {
        let mut x_new = x.clone();
        let mut ax = Array1::<f64>::zeros(a.shape()[0]);
        leto_ops::matvec(&a.view(), &x.view(), &mut ax.view_mut())
            .expect("invariant: system matrix columns match model length");
        let mut residual = b - &ax;
        for (value, &row_sum) in residual.iter_mut().zip(row_norms.iter()) {
            *value = if row_sum > 0.0 { *value / row_sum } else { 0.0 };
        }
        let at = a.transpose([1, 0]).unwrap();
        let mut backproj = Array1::<f64>::zeros(a.shape()[1]);
        leto_ops::matvec(&at, &residual.view(), &mut backproj.view_mut())
            .expect("invariant: transposed matrix columns match residual length");

        for (j, &col_norm) in col_norms.iter().enumerate() {
            if col_norm > 0.0 {
                x_new[j] += self.config.relaxation_factor * (backproj[j] / col_norm);
            }
            if !x_new[j].is_finite() {
                return Err(KwaversError::InvalidInput(
                    "SIRT update is not representable".to_owned(),
                ));
            }
        }

        Ok(x_new)
    }

    /// ART iteration: `x^(k+1) = x^(k) + (λ/‖aᵢ‖²)·aᵢᵀ·(bᵢ − aᵢ·x^(k))`.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn art_iteration(
        &self,
        a: &Array2<f64>,
        x: &mut Array1<f64>,
        b: &Array1<f64>,
        row_norms: &Array1<f64>,
    ) -> KwaversResult<()> {
        let [m, _n] = a.shape();

        for i in 0..m {
            let row = a.index_axis(0, i).unwrap();
            let row_norm_sq = row_norms[i] * row_norms[i];

            if row_norm_sq > 1e-12 {
                let residual = b[i]
                    - leto_ops::dot(&row, &x.view())
                        .expect("invariant: matrix row and model share length n");
                let update = self.config.relaxation_factor * residual / row_norm_sq;

                for (j, &a_ij) in row.iter().enumerate() {
                    x[j] += update * a_ij;
                }
            }
        }

        Ok(())
    }

    // ==================== Helper Functions ====================

    fn compute_row_norms(a: &Array2<f64>) -> Array1<f64> {
        let [m, _n] = a.shape();
        let mut norms = Array1::zeros(m);
        for i in 0..m {
            norms[i] = a
                .index_axis::<1>(0, i)
                .unwrap()
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
        }
        norms
    }

    fn compute_sirt_weights(a: &Array2<f64>, axis: usize) -> KwaversResult<Array1<f64>> {
        let [m, n] = a.shape();
        let count = if axis == 0 { m } else { n };
        let mut sums = Array1::zeros(count);
        for i in 0..m {
            for j in 0..n {
                let index = if axis == 0 { i } else { j };
                sums[index] += a[[i, j]].abs();
            }
        }
        if sums.iter().any(|value: &f64| !value.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "SIRT absolute row/column sums must be finite".to_owned(),
            ));
        }
        Ok(sums)
    }

    pub(super) fn reshape_to_3d(x: &Array1<f64>, grid_size: (usize, usize, usize)) -> Array3<f64> {
        let mut img = Array3::zeros(grid_size);
        for (idx, &val) in x.iter().enumerate() {
            let (i, j, k) = Self::linear_to_3d(idx, grid_size);
            img[[i, j, k]] = val;
        }
        img
    }

    pub(super) fn reshape_to_1d(img: &Array3<f64>) -> Array1<f64> {
        let [nx, ny, nz] = img.shape();
        let mut x = Array1::zeros(nx * ny * nz);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let idx = Self::to_linear_index(i, j, k, (nx, ny, nz));
                    x[idx] = img[[i, j, k]];
                }
            }
        }
        x
    }

    fn linear_to_3d(idx: usize, grid_size: (usize, usize, usize)) -> (usize, usize, usize) {
        let (_nx, ny, nz) = grid_size;
        let i = idx / (ny * nz);
        let j = (idx % (ny * nz)) / nz;
        let k = idx % nz;
        (i, j, k)
    }

    fn to_linear_index(i: usize, j: usize, k: usize, grid_size: (usize, usize, usize)) -> usize {
        i * grid_size.1 * grid_size.2 + j * grid_size.2 + k
    }
}
