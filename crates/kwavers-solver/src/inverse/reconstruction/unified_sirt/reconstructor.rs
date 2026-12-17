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
use kwavers_math::inverse_problems::{ModelRegularizer3D, RegularizationConfig};
use leto::{Array1, Array2, Array3};
use log::debug;

use super::config::{SirtAlgorithm, SirtConfig, SirtResult};
use crate::inverse::reconstruction::photoacoustic::tv_proximal;

/// Unified iterative reconstructor for SIRT, ART, and OSEM.
#[derive(Debug)]
pub struct SirtReconstructor {
    config: SirtConfig,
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
        let mut tv_dual = Vec::new();
        let regularizer = ModelRegularizer3D::new(RegularizationConfig {
            tv_weight: 0.0,
            ..self.config.regularization
        });

        for iteration in 0..self.config.max_iterations {
            let previous = self.config.regularization.is_active().then(|| x.clone());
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

            if let Some(previous) = previous {
                x = self.regularized_step(&regularizer, &previous, &x, grid_size, &mut tv_dual)?;
            }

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

            if is_sirt {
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
                    return Ok(SirtResult {
                        image: Self::reshape_to_3d(&x, grid_size),
                        iterations: iteration + 1,
                        final_residual: residual_norm,
                        residual_history,
                        converged,
                        computation_time: start_time.elapsed().as_secs_f64(),
                    });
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
                    return Ok(SirtResult {
                        image: Self::reshape_to_3d(&x, grid_size),
                        iterations: iteration + 1,
                        final_residual: residual_norm,
                        residual_history,
                        converged: true,
                        computation_time: start_time.elapsed().as_secs_f64(),
                    });
                }
            }
        }

        let final_residual = residual_history.last().copied().unwrap_or(0.0);
        Ok(SirtResult {
            image: Self::reshape_to_3d(&x, grid_size),
            iterations: self.config.max_iterations,
            final_residual,
            residual_history,
            converged: false,
            computation_time: start_time.elapsed().as_secs_f64(),
        })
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

    /// Forward-backward regularized step (kwavers#1386).
    ///
    /// The data step `x_data = x − λ·g_data` defines the data-term gradient
    /// `g_data = (x − x_data)/λ`; for SIRT this is `C·Aᵀ·R·(A·x − b)`, SIRT
    /// being preconditioned gradient descent on `½‖A·x − b‖²_R` (Gregor &
    /// Fessler 2015, IEEE TCI 1(1):44–55, §II). The forward step adds the
    /// smooth penalty gradients at the current iterate `x` (Tikhonov `w·x`,
    /// L1 `w·sign(x)`, smoothness filtering of the gradient) and steps to
    /// `v = x − λ·(g_data + ∇R(x))`, so the iterate itself, not a zero model,
    /// is regularized. TV is the backward step: `x⁺ = prox_{λ·w·TV}(v)`
    /// (Combettes & Wajs 2005, Multiscale Model. Simul. 4(4):1168, eq. 3.6),
    /// computed over all three axes by the photoacoustic solver's
    /// gap-certified dual ROF solver, warm-started from the previous
    /// iteration's dual. It is stable for any TV weight and uses the exact
    /// TV, so `tv_epsilon` does not apply; an explicit smoothed-TV gradient
    /// step needs `λ·w·8/√ε < 2` and cycles beyond it.
    ///
    /// # Errors
    /// Returns `Err` if the TV proximal objective is not finite.
    fn regularized_step(
        &self,
        regularizer: &ModelRegularizer3D,
        previous: &Array1<f64>,
        data_step: &Array1<f64>,
        grid_size: (usize, usize, usize),
        tv_dual: &mut Vec<[f64; 3]>,
    ) -> KwaversResult<Array1<f64>> {
        let step = self.config.relaxation_factor;
        let data_gradient =
            Array1::from_shape_fn(previous.len(), |[j]| (previous[j] - data_step[j]) / step);
        let mut gradient = Self::reshape_to_3d(&data_gradient, grid_size);
        regularizer.apply_to_gradient(&mut gradient, &Self::reshape_to_3d(previous, grid_size));
        let gradient = Self::reshape_to_1d(&gradient);
        let forward = Array1::from_shape_fn(previous.len(), |[j]| {
            step.mul_add(-gradient[j], previous[j])
        });
        let tv_weight = self.config.regularization.tv_weight;
        if tv_weight > 0.0 {
            let shape = [grid_size.0, grid_size.1, grid_size.2];
            tv_proximal(&forward, step * tv_weight, shape, tv_dual)
        } else {
            Ok(forward)
        }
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

    fn reshape_to_3d(x: &Array1<f64>, grid_size: (usize, usize, usize)) -> Array3<f64> {
        let mut img = Array3::zeros(grid_size);
        for (idx, &val) in x.iter().enumerate() {
            let (i, j, k) = Self::linear_to_3d(idx, grid_size);
            img[[i, j, k]] = val;
        }
        img
    }

    fn reshape_to_1d(img: &Array3<f64>) -> Array1<f64> {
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
