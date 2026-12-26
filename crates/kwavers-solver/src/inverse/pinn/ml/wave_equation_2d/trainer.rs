use super::config::{PinnConfig2D, TrainingMetrics2D};
use super::geometry::WaveGeometry2D;
use super::model::PinnWave2D;
use super::optimizer::SimpleOptimizer2D;
use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, Array2};

/// Training state for the 2D PINN.
#[derive(Debug)]
pub struct PinnTrainer2D<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// The neural network
    pub pinn: PinnWave2D<B>,
    /// The geometry definition
    pub geometry: WaveGeometry2D,
    /// Simple optimizer for parameter updates
    pub optimizer: SimpleOptimizer2D,
}

fn var_col<B: coeus_ops::BackendOps<f32> + Default>(
    vals: &[f32],
    backend: &B,
) -> KwaversResult<Var<f32, B>> {
    be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![vals.len(), 1],
            vals,
            backend,
        ))?,
        false,
    ))
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnTrainer2D<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// New trainer.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new_trainer(config: PinnConfig2D, geometry: WaveGeometry2D) -> KwaversResult<Self> {
        let pinn = PinnWave2D::new(config.clone())?;
        let optimizer = SimpleOptimizer2D::new(config.learning_rate as f32);

        Ok(Self {
            pinn,
            geometry,
            optimizer,
        })
    }

    /// Train.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    // Independent training data arrays and hyperparameters with no cohesive
    // sub-grouping; bundling would not clarify the call site.
    #[allow(clippy::too_many_arguments)]
    pub fn train(
        &mut self,
        x_data: &Array1<f64>,
        y_data: &Array1<f64>,
        t_data: &Array1<f64>,
        u_data: &Array2<f64>,
        wave_speed: f64,
        config: &PinnConfig2D,
        epochs: usize,
    ) -> KwaversResult<TrainingMetrics2D> {
        self.train_with_callback(
            x_data,
            y_data,
            t_data,
            u_data,
            wave_speed,
            config,
            epochs,
            |_, _| true,
        )
    }
    /// Train with callback.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Returns [`crate::KwaversError::Numerical`] if the precondition for a Numerical-class constraint is violated.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn train_with_callback<F>(
        &mut self,
        x_data: &Array1<f64>,
        y_data: &Array1<f64>,
        t_data: &Array1<f64>,
        u_data: &Array2<f64>,
        wave_speed: f64,
        config: &PinnConfig2D,
        epochs: usize,
        mut callback: F,
    ) -> KwaversResult<TrainingMetrics2D>
    where
        F: FnMut(usize, &TrainingMetrics2D) -> bool,
    {
        use std::time::Instant;

        if (x_data.len()) != (y_data.len())
            || (x_data.len()) != (t_data.len())
            || (x_data.len()) != u_data.shape()[0]
        {
            return Err(KwaversError::InvalidInput(
                "Data dimensions must match".into(),
            ));
        }

        let start_time = Instant::now();
        let mut metrics = TrainingMetrics2D {
            total_loss: Vec::with_capacity(epochs),
            data_loss: Vec::with_capacity(epochs),
            pde_loss: Vec::with_capacity(epochs),
            bc_loss: Vec::with_capacity(epochs),
            ic_loss: Vec::with_capacity(epochs),
            training_time_secs: 0.0,
            epochs_completed: 0,
        };

        let backend = B::default();

        let x_data_vec: Vec<f32> = x_data.iter().map(|&v| v as f32).collect();
        let y_data_vec: Vec<f32> = y_data.iter().map(|&v| v as f32).collect();
        let t_data_vec: Vec<f32> = t_data.iter().map(|&v| v as f32).collect();
        let u_data_vec: Vec<f32> = u_data.iter().map(|&v| v as f32).collect();

        let x_data_var = var_col(&x_data_vec, &backend)?;
        let y_data_var = var_col(&y_data_vec, &backend)?;
        let t_data_var = var_col(&t_data_vec, &backend)?;
        let u_data_var = var_col(&u_data_vec, &backend)?;

        let (t_min, t_max) = t_data_vec
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let (t_lo, t_hi) = if t_min.is_finite() && t_max.is_finite() && t_max > t_min {
            (t_min, t_max)
        } else {
            (0.0_f32, 1.0_f32)
        };
        let n_colloc = config.num_collocation_points;
        let (x_colloc, y_colloc) = self.geometry.sample_points(n_colloc);
        let t_colloc_vec: Vec<f32> = (0..n_colloc)
            .map(|i| t_lo + (t_hi - t_lo) * (i as f32 / n_colloc.max(1) as f32))
            .collect();
        let x_colloc_vec: Vec<f32> = x_colloc.iter().map(|&v| v as f32).collect();
        let y_colloc_vec: Vec<f32> = y_colloc.iter().map(|&v| v as f32).collect();

        let x_colloc_var = var_col(&x_colloc_vec, &backend)?;
        let y_colloc_var = var_col(&y_colloc_vec, &backend)?;
        let t_colloc_var = var_col(&t_colloc_vec, &backend)?;

        let (x_bc, y_bc, t_bc, u_bc) =
            self.generate_boundary_conditions(config, t_lo, t_hi, &backend)?;
        let (x_ic, y_ic, t_ic, u_ic) = self.generate_initial_conditions(
            &x_data_vec,
            &y_data_vec,
            &t_data_vec,
            &u_data_vec,
            t_lo,
            &backend,
        )?;

        for epoch in 0..epochs {
            // Var gradients accumulate across `backward()` calls (unlike the previous autograd path's
            // per-call-graph `Gradients`, implicitly fresh each step); zero
            // them before this epoch's forward+backward or they carry over.
            for p in self.pinn.parameters() {
                be(p.zero_grad())?;
            }

            let (total_loss, data_loss, pde_loss, bc_loss, ic_loss) =
                self.pinn.compute_physics_loss(
                    &x_data_var,
                    &y_data_var,
                    &t_data_var,
                    &u_data_var,
                    &x_colloc_var,
                    &y_colloc_var,
                    &t_colloc_var,
                    &x_bc,
                    &y_bc,
                    &t_bc,
                    &u_bc,
                    &x_ic,
                    &y_ic,
                    &t_ic,
                    &u_ic,
                    wave_speed,
                    config.loss_weights,
                )?;

            let total_val = total_loss.tensor.as_slice()[0] as f64;
            let data_val = data_loss.tensor.as_slice()[0] as f64;
            let pde_val = pde_loss.tensor.as_slice()[0] as f64;
            let bc_val = bc_loss.tensor.as_slice()[0] as f64;
            let ic_val = ic_loss.tensor.as_slice()[0] as f64;

            if !total_val.is_finite()
                || !data_val.is_finite()
                || !pde_val.is_finite()
                || !bc_val.is_finite()
                || !ic_val.is_finite()
            {
                return Err(KwaversError::Numerical(
                    kwavers_core::error::NumericalError::NaN {
                        operation: "training_loss_2d".to_string(),
                        inputs: format!(
                            "epoch {}: total={}, data={}, pde={}, bc={}, ic={}",
                            epoch, total_val, data_val, pde_val, bc_val, ic_val
                        ),
                    },
                ));
            }

            metrics.total_loss.push(total_val);
            metrics.data_loss.push(data_val);
            metrics.pde_loss.push(pde_val);
            metrics.bc_loss.push(bc_val);
            metrics.ic_loss.push(ic_val);
            metrics.epochs_completed = epoch + 1;

            total_loss.backward().map_err(|error| {
                KwaversError::InternalError(format!("2D wave PINN backward: {error}"))
            })?;
            self.pinn = self.optimizer.step(self.pinn.clone())?;

            if epoch % 100 == 0 {
                log::info!("Epoch {}/{}: total_loss={:.6e}", epoch, epochs, total_val);
            }

            if !callback(epoch, &metrics) {
                break;
            }
        }

        metrics.training_time_secs = start_time.elapsed().as_secs_f64();
        Ok(metrics)
    }

    #[allow(clippy::type_complexity)] // (x, y, t, u) boundary-condition tensors, no cohesive grouping
    fn generate_boundary_conditions(
        &self,
        _config: &PinnConfig2D,
        t_lo: f32,
        t_hi: f32,
        backend: &B,
    ) -> KwaversResult<(Var<f32, B>, Var<f32, B>, Var<f32, B>, Var<f32, B>)> {
        let n_space = 10usize;
        let n_time = 5usize;
        let boundary_xy = sample_boundary_xy(&self.geometry, n_space);
        let n_bc = boundary_xy.len() * n_time;
        let mut x_bc = Vec::with_capacity(n_bc);
        let mut y_bc = Vec::with_capacity(n_bc);
        let mut t_bc = Vec::with_capacity(n_bc);
        let mut u_bc = Vec::with_capacity(n_bc);

        let t_span = t_hi - t_lo;
        let t_denom = (n_time - 1) as f32;

        // Tensor-product sampling over (geometry boundary × time) so BCs lie on
        // the actual boundary of non-rectangular variants and span the full
        // boundary-time surface rather than a single diagonal line (#1461).
        for (x, y) in boundary_xy {
            for j in 0..n_time {
                let ft = j as f32 / t_denom;
                x_bc.push(x as f32);
                y_bc.push(y as f32);
                t_bc.push(t_lo + t_span * ft);
                u_bc.push(0.0);
            }
        }

        Ok((
            var_col(&x_bc, backend)?,
            var_col(&y_bc, backend)?,
            var_col(&t_bc, backend)?,
            var_col(&u_bc, backend)?,
        ))
    }

    #[allow(clippy::type_complexity)] // (x, y, t, u) initial-condition tensors, no cohesive grouping
    fn generate_initial_conditions(
        &self,
        x_data: &[f32],
        y_data: &[f32],
        t_data: &[f32],
        u_data: &[f32],
        t_lo: f32,
        backend: &B,
    ) -> KwaversResult<(Var<f32, B>, Var<f32, B>, Var<f32, B>, Var<f32, B>)> {
        let tol = (t_data.iter().fold(0.0_f32, |m, &t| m.max((t - t_lo).abs())) * 1e-4).max(1e-12);
        let mut x_ic_vec = Vec::new();
        let mut y_ic_vec = Vec::new();
        let mut t_ic_vec = Vec::new();
        let mut u_ic_vec = Vec::new();
        for i in 0..t_data.len() {
            if (t_data[i] - t_lo).abs() <= tol {
                x_ic_vec.push(x_data[i]);
                y_ic_vec.push(y_data[i]);
                t_ic_vec.push(t_data[i]);
                u_ic_vec.push(u_data[i]);
            }
        }
        if x_ic_vec.is_empty() && !x_data.is_empty() {
            // Fall back to the earliest data slice rather than imposing an invented IC.
            x_ic_vec.push(x_data[0]);
            y_ic_vec.push(y_data[0]);
            t_ic_vec.push(t_data[0]);
            u_ic_vec.push(u_data[0]);
        }

        Ok((
            var_col(&x_ic_vec, backend)?,
            var_col(&y_ic_vec, backend)?,
            var_col(&t_ic_vec, backend)?,
            var_col(&u_ic_vec, backend)?,
        ))
    }

    pub fn pinn(&self) -> &PinnWave2D<B> {
        &self.pinn
    }
}

/// Sample points along a closed polyline `vertices` with `n_per_edge` samples
/// per segment (excluding the duplicated endpoint so adjacent edges join cleanly).
fn sample_polyline_edges(vertices: &[(f64, f64)], n_per_edge: usize, out: &mut Vec<(f64, f64)>) {
    let n = vertices.len();
    if n < 2 || n_per_edge == 0 {
        return;
    }
    let denom = n_per_edge as f64;
    for i in 0..n {
        let (x0, y0) = vertices[i];
        let (x1, y1) = vertices[(i + 1) % n];
        for s_idx in 0..n_per_edge {
            let s = s_idx as f64 / denom;
            out.push((x0 + (x1 - x0) * s, y0 + (y1 - y0) * s));
        }
    }
}

/// Sample boundary points `(x, y)` on the actual boundary of `geometry` (#1461).
///
/// Covers `Rectangular`, `Circular`, `LShaped`, `Polygonal` (including holes),
/// `ParametricCurve`, `AdaptiveMesh`, and `MultiRegion` (excluding shared
/// internal interfaces covered by another sub-region).
pub(crate) fn sample_boundary_xy(
    geometry: &WaveGeometry2D,
    n_per_segment: usize,
) -> Vec<(f64, f64)> {
    let n_seg = n_per_segment.max(1);
    let mut out = Vec::new();
    match geometry {
        WaveGeometry2D::Rectangular {
            x_min,
            x_max,
            y_min,
            y_max,
        } => {
            let corners = [
                (*x_min, *y_min),
                (*x_max, *y_min),
                (*x_max, *y_max),
                (*x_min, *y_max),
            ];
            sample_polyline_edges(&corners, n_seg, &mut out);
        }
        WaveGeometry2D::Circular {
            x_center,
            y_center,
            radius,
        } => {
            let total = 4 * n_seg;
            out.reserve(total);
            for i in 0..total {
                let theta = std::f64::consts::TAU * (i as f64) / (total as f64);
                let (sin_t, cos_t) = theta.sin_cos();
                out.push((x_center + radius * cos_t, y_center + radius * sin_t));
            }
        }
        WaveGeometry2D::LShaped {
            x_min,
            x_max,
            y_min,
            y_max,
            notch_x,
            notch_y,
        } => {
            let corners = [
                (*x_min, *y_min),
                (*x_max, *y_min),
                (*x_max, *notch_y),
                (*notch_x, *notch_y),
                (*notch_x, *y_max),
                (*x_min, *y_max),
            ];
            sample_polyline_edges(&corners, n_seg, &mut out);
        }
        WaveGeometry2D::Polygonal { vertices, holes } => {
            sample_polyline_edges(vertices, n_seg, &mut out);
            for hole in holes {
                sample_polyline_edges(hole, n_seg, &mut out);
            }
        }
        WaveGeometry2D::ParametricCurve {
            x_func,
            y_func,
            t_min,
            t_max,
            ..
        } => {
            let total = 4 * n_seg;
            out.reserve(total);
            let denom = (total - 1).max(1) as f64;
            for i in 0..total {
                let t = t_min + (t_max - t_min) * (i as f64) / denom;
                out.push((x_func(t), y_func(t)));
            }
        }
        WaveGeometry2D::AdaptiveMesh { base_geometry, .. } => {
            return sample_boundary_xy(base_geometry, n_seg);
        }
        WaveGeometry2D::MultiRegion { regions, .. } => {
            let per_region = (n_seg / regions.len().max(1)).max(1);
            let mut raw = Vec::new();
            for (idx, (sub, _)) in regions.iter().enumerate() {
                for (px, py) in sample_boundary_xy(sub, per_region) {
                    let covered_by_other = regions
                        .iter()
                        .enumerate()
                        .any(|(j, (other, _))| j != idx && other.contains(px, py));
                    if !covered_by_other {
                        out.push((px, py));
                    }
                    raw.push((px, py));
                }
            }
            if out.is_empty() {
                return raw;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_boundary_xy_matches_actual_non_rectangular_boundaries() {
        // Circular: every point sits at radius r from center.
        let circle = WaveGeometry2D::circular(1.0, -0.5, 0.75);
        let pts = sample_boundary_xy(&circle, 10);
        assert_eq!(pts.len(), 40);
        for (x, y) in pts {
            let r = ((x - 1.0).powi(2) + (y + 0.5).powi(2)).sqrt();
            assert!(
                (r - 0.75).abs() < 1e-12,
                "circle BC point off boundary: r={r}"
            );
        }

        // LShaped: no point lies strictly inside the removed notch quadrant.
        let lshape = WaveGeometry2D::l_shaped(0.0, 2.0, 0.0, 2.0, 1.0, 1.0);
        let lpts = sample_boundary_xy(&lshape, 8);
        assert_eq!(lpts.len(), 48);
        for (x, y) in &lpts {
            assert!(
                !(*x > 1.0 + 1e-12 && *y > 1.0 + 1e-12),
                "LShaped BC point ({x}, {y}) inside removed notch"
            );
        }
        assert!(
            lpts.iter()
                .any(|(x, y)| (*x - 1.0).abs() < 1e-12 && *y > 1.0 && *y < 2.0),
            "LShaped inner vertical notch edge missing"
        );

        // Polygonal (triangle with hole): points lie on outer edges or hole edges.
        let tri = WaveGeometry2D::polygonal(
            vec![(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)],
            vec![vec![(0.2, 0.2), (0.6, 0.2), (0.2, 0.6)]],
        );
        let ppts = sample_boundary_xy(&tri, 5);
        assert_eq!(ppts.len(), 30);
        assert!(
            ppts.iter().all(|(x, y)| *x + *y <= 2.0 + 1e-12),
            "Polygonal BC point outside triangle hypotenuse"
        );

        // MultiRegion: shared internal edge x = 1.0 is excluded.
        let left = WaveGeometry2D::rectangular(0.0, 1.0, 0.0, 1.0);
        let right = WaveGeometry2D::rectangular(1.0, 2.0, 0.0, 1.0);
        let mr = WaveGeometry2D::multi_region(vec![(left, 0), (right, 1)], Vec::new());
        let mr_pts = sample_boundary_xy(&mr, 10);
        assert!(!mr_pts.is_empty());
        assert!(
            mr_pts.iter().all(|(x, _)| (*x - 1.0).abs() > 1e-12),
            "MultiRegion BC sampled shared internal interface x = 1.0"
        );
    }
}
