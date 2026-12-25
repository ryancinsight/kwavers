use super::core::PinnWave3D;
use crate::inverse::pinn::be;
use crate::inverse::pinn::ml::wave_equation_3d::config::LossWeights3D;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Derive the boundary-sampler stream seed for one epoch.
///
/// Consecutive epochs must draw distinct boundary points (fresh samples per
/// face are the whole point of the design), yet the same
/// `(boundary_seed, epoch)` must reproduce the same stream. The mix below has
/// the properties the sampler needs:
///
/// - a fixed seed reproduces a fixed stream for each epoch;
/// - at a fixed seed, distinct epochs draw distinct streams -- the stream seed
///   differs by `Δe·M` (mod 2^64) with an odd multiplier `M`, which is nonzero
///   for distinct epochs;
/// - at a fixed epoch, distinct seeds draw distinct streams, since the
///   splitmix64 finalizer is a bijection on `u64`.
///
/// Two *different* `(seed, epoch)` pairs can still collide when the seeds
/// differ by exactly `Δe·M` (mod 2^64); with epoch counts in the thousands and
/// seeds well inside 2^64 that is a coincidence of the configuration, not a
/// stream silently shared between unrelated runs. A naive `boundary_seed ^
/// epoch` would do worse, mapping `(0, 1)` and `(1, 0)` to the same stream.
fn per_epoch_boundary_seed(boundary_seed: u64, epoch: usize) -> u64 {
    let mixed = boundary_seed
        .wrapping_add((epoch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    let z = mixed ^ (mixed >> 30);
    let z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = z ^ (z >> 27);
    let z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Draw the six face point sets that make up one epoch's boundary samples.
///
/// Returns the x/y/z/t coordinate lists for `6 × n_per_face × t_samples`
/// points: `n_per_face` points on each of the `x = x_min`, `x = x_max`,
/// `y = y_min`, `y = y_max`, `z = z_min`, `z = z_max` faces, replicated across
/// `t_samples` time slices. The draw is a pure function of the stream, which
/// the caller seeds from `(boundary_seed, epoch)`, so the same run
/// configuration reproduces the same boundary samples while consecutive epochs
/// differ.
fn sample_boundary_points(
    (x_min, x_max, y_min, y_max, z_min, z_max): (f64, f64, f64, f64, f64, f64),
    n_per_face: usize,
    t_samples: usize,
    rng: &mut ChaCha8Rng,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let capacity = 6 * n_per_face * t_samples;
    let mut xs = Vec::with_capacity(capacity);
    let mut ys = Vec::with_capacity(capacity);
    let mut zs = Vec::with_capacity(capacity);
    let mut ts = Vec::with_capacity(capacity);

    for t_idx in 0..t_samples {
        let t = (t_idx as f64 / (t_samples - 1) as f64).clamp(0.0, 1.0) as f32;

        for _ in 0..n_per_face {
            xs.push(x_min as f32);
            ys.push((y_min + rng.gen::<f64>() * (y_max - y_min)) as f32);
            zs.push((z_min + rng.gen::<f64>() * (z_max - z_min)) as f32);
            ts.push(t);
        }
        for _ in 0..n_per_face {
            xs.push(x_max as f32);
            ys.push((y_min + rng.gen::<f64>() * (y_max - y_min)) as f32);
            zs.push((z_min + rng.gen::<f64>() * (z_max - z_min)) as f32);
            ts.push(t);
        }
        for _ in 0..n_per_face {
            xs.push((x_min + rng.gen::<f64>() * (x_max - x_min)) as f32);
            ys.push(y_min as f32);
            zs.push((z_min + rng.gen::<f64>() * (z_max - z_min)) as f32);
            ts.push(t);
        }
        for _ in 0..n_per_face {
            xs.push((x_min + rng.gen::<f64>() * (x_max - x_min)) as f32);
            ys.push(y_max as f32);
            zs.push((z_min + rng.gen::<f64>() * (z_max - z_min)) as f32);
            ts.push(t);
        }
        for _ in 0..n_per_face {
            xs.push((x_min + rng.gen::<f64>() * (x_max - x_min)) as f32);
            ys.push((y_min + rng.gen::<f64>() * (y_max - y_min)) as f32);
            zs.push(z_min as f32);
            ts.push(t);
        }
        for _ in 0..n_per_face {
            xs.push((x_min + rng.gen::<f64>() * (x_max - x_min)) as f32);
            ys.push((y_min + rng.gen::<f64>() * (y_max - y_min)) as f32);
            zs.push(z_max as f32);
            ts.push(t);
        }
    }

    (xs, ys, zs, ts)
}

/// Decomposed physics-informed loss components returned by
/// `compute_physics_loss`: `(total, data, pde, boundary, initial)` scalar losses.
#[allow(clippy::type_complexity)] // 5 independent scalar losses, no cohesive grouping
type PhysicsLossComponents3D<B> = (
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
);

/// Adaptive loss scaling for normalization
///
/// Tracks exponential moving averages of loss component magnitudes
/// to prevent any single component from dominating during training.
///
/// # Mathematical Specification
///
/// For each loss component L ∈ {data, pde, bc, ic}:
///   scale_t = α × |L_t| + (1-α) × scale_{t-1}
///
/// Normalized loss: L_norm = L / (scale + ε)
#[derive(Debug, Clone)]
pub struct LossScales {
    pub data_scale: f32,
    pub pde_scale: f32,
    pub bc_scale: f32,
    pub ic_scale: f32,
    pub ema_alpha: f32,
}

impl LossScales {
    fn update(&mut self, data_loss: f32, pde_loss: f32, bc_loss: f32, ic_loss: f32) {
        let alpha = self.ema_alpha;
        self.data_scale = alpha * data_loss.abs() + (1.0 - alpha) * self.data_scale;
        self.pde_scale = alpha * pde_loss.abs() + (1.0 - alpha) * self.pde_scale;
        self.bc_scale = alpha * bc_loss.abs() + (1.0 - alpha) * self.bc_scale;
        self.ic_scale = alpha * ic_loss.abs() + (1.0 - alpha) * self.ic_scale;
    }
}

/// Sample boundary points `(x, y, z, t)` on the actual surface of `geometry`
/// over the time window `[t_lo, t_hi]` (#1472).
///
/// For `Geometry3D::MultiRegion`, recursively samples each sub-region's true
/// boundary and drops points that fall on/inside another sub-region so interior
/// shared interfaces are not forced to `u = 0`.
fn sample_geometry_boundary_points(
    geometry: &crate::inverse::pinn::ml::wave_equation_3d::geometry::Geometry3D,
    n_bc_per_face: usize,
    t_samples: usize,
    t_lo: f32,
    t_hi: f32,
    rng: &mut ChaCha8Rng,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    use crate::inverse::pinn::ml::wave_equation_3d::geometry::Geometry3D;

    match geometry {
        Geometry3D::Spherical {
            x_center,
            y_center,
            z_center,
            radius,
        } => {
            let total = n_bc_per_face * 6;
            let mut bx = Vec::with_capacity(total);
            let mut by = Vec::with_capacity(total);
            let mut bz = Vec::with_capacity(total);
            let mut bt = Vec::with_capacity(total);
            for _ in 0..total {
                let u: f64 = rng.gen_range(-1.0..=1.0);
                let phi: f64 = rng.gen_range(0.0..std::f64::consts::TAU);
                let s = (1.0 - u * u).max(0.0).sqrt();
                let (sin_p, cos_p) = phi.sin_cos();
                bx.push((x_center + radius * s * cos_p) as f32);
                by.push((y_center + radius * s * sin_p) as f32);
                bz.push((z_center + radius * u) as f32);
                bt.push(t_lo + rng.gen::<f32>() * (t_hi - t_lo));
            }
            (bx, by, bz, bt)
        }
        Geometry3D::Cylindrical {
            x_center,
            y_center,
            z_min,
            z_max,
            radius,
        } => {
            let total = n_bc_per_face * 6;
            let mut bx = Vec::with_capacity(total);
            let mut by = Vec::with_capacity(total);
            let mut bz = Vec::with_capacity(total);
            let mut bt = Vec::with_capacity(total);
            let n_side = total * 2 / 3;
            for idx in 0..total {
                let phi: f64 = rng.gen_range(0.0..std::f64::consts::TAU);
                let (sin_p, cos_p) = phi.sin_cos();
                if idx < n_side {
                    bx.push((x_center + radius * cos_p) as f32);
                    by.push((y_center + radius * sin_p) as f32);
                    bz.push(rng.gen_range(*z_min..=*z_max) as f32);
                } else {
                    let r = radius * rng.gen::<f64>().sqrt();
                    bx.push((x_center + r * cos_p) as f32);
                    by.push((y_center + r * sin_p) as f32);
                    bz.push((if idx % 2 == 0 { *z_min } else { *z_max }) as f32);
                }
                bt.push(t_lo + rng.gen::<f32>() * (t_hi - t_lo));
            }
            (bx, by, bz, bt)
        }
        Geometry3D::Rectangular { .. } => {
            let bbox = geometry.bounding_box();
            let (bx, by, bz, mut bt) =
                sample_boundary_points(bbox, n_bc_per_face, t_samples, rng);
            let span = t_hi - t_lo;
            for t in &mut bt {
                *t = t_lo + (*t) * span;
            }
            (bx, by, bz, bt)
        }
        Geometry3D::MultiRegion { regions, .. } => {
            let mut bx = Vec::new();
            let mut by = Vec::new();
            let mut bz = Vec::new();
            let mut bt = Vec::new();
            let mut raw_bx = Vec::new();
            let mut raw_by = Vec::new();
            let mut raw_bz = Vec::new();
            let mut raw_bt = Vec::new();
            let per_region = (n_bc_per_face / regions.len().max(1)).max(1);
            for (idx, (sub, _)) in regions.iter().enumerate() {
                let (sx, sy, sz, st) =
                    sample_geometry_boundary_points(sub, per_region, t_samples, t_lo, t_hi, rng);
                for k in 0..sx.len() {
                    let (px, py, pz) = (f64::from(sx[k]), f64::from(sy[k]), f64::from(sz[k]));
                    let covered_by_other = regions
                        .iter()
                        .enumerate()
                        .any(|(j, (other, _))| j != idx && other.contains(px, py, pz));
                    if !covered_by_other {
                        bx.push(sx[k]);
                        by.push(sy[k]);
                        bz.push(sz[k]);
                        bt.push(st[k]);
                    }
                    raw_bx.push(sx[k]);
                    raw_by.push(sy[k]);
                    raw_bz.push(sz[k]);
                    raw_bt.push(st[k]);
                }
            }
            if bx.is_empty() {
                (raw_bx, raw_by, raw_bz, raw_bt)
            } else {
                (bx, by, bz, bt)
            }
        }
    }
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnWave3D<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Compute physics-informed loss with all components
    ///
    /// Returns `(total_loss, data_loss, pde_loss, bc_loss, ic_loss)`.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    // Independent data/collocation/initial tensors plus weights and mutable
    // loss-scale state with no cohesive sub-grouping; bundling would not clarify
    // the call site.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_physics_loss(
        &self,
        x_data: &Var<f32, B>,
        y_data: &Var<f32, B>,
        z_data: &Var<f32, B>,
        t_data: &Var<f32, B>,
        u_data: &Var<f32, B>,
        x_colloc: &Var<f32, B>,
        y_colloc: &Var<f32, B>,
        z_colloc: &Var<f32, B>,
        t_colloc: &Var<f32, B>,
        x_ic: &Var<f32, B>,
        y_ic: &Var<f32, B>,
        z_ic: &Var<f32, B>,
        t_ic: &Var<f32, B>,
        u_ic: &Var<f32, B>,
        v_ic: Option<&Var<f32, B>>,
        weights: &LossWeights3D,
        loss_scales: &mut LossScales,
        epoch: usize,
    ) -> KwaversResult<PhysicsLossComponents3D<B>> {
        // Data loss: MSE between predictions and training data
        let u_pred = self.pinn.forward(x_data, y_data, z_data, t_data)?;
        let data_diff = be(coeus_autograd::sub(&u_pred, u_data))?;
        let data_loss_raw = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &data_diff, &data_diff,
        ))?))?;

        // PDE loss: MSE of PDE residual at collocation points
        let pde_residual =
            self.pinn
                .compute_pde_residual(x_colloc, y_colloc, z_colloc, t_colloc, |x, y, z| {
                    self.get_wave_speed(x, y, z)
                })?;
        let pde_loss_raw = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &pde_residual,
            &pde_residual,
        ))?))?;

        // Boundary condition loss: sample domain boundaries over the data time window (#1472).
        let (t_lo, t_hi) = {
            let ts = t_data.tensor.as_slice();
            let lo = ts.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = ts.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if lo.is_finite() && hi.is_finite() && hi >= lo {
                (lo, hi)
            } else {
                (0.0_f32, 1.0_f32)
            }
        };
        let bc_loss_raw = self.compute_bc_loss_internal(epoch, t_lo, t_hi)?;

        // Initial condition loss: displacement + optional velocity at t=0.
        let u_ic_pred = self.pinn.forward(x_ic, y_ic, z_ic, t_ic)?;
        let ic_disp_diff = be(coeus_autograd::sub(&u_ic_pred, u_ic))?;
        let ic_disp_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &ic_disp_diff,
            &ic_disp_diff,
        ))?))?;

        let ic_loss_raw = if let Some(v_ic_var) = v_ic {
            let t_span = (t_hi - t_lo).max(0.0_f32);
            let du_dt = self.compute_temporal_derivative_at_t0(x_ic, y_ic, z_ic, t_ic, t_span)?;
            let ic_vel_diff = be(coeus_autograd::sub(&du_dt, v_ic_var))?;
            let ic_vel_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
                &ic_vel_diff,
                &ic_vel_diff,
            ))?))?;

            be(coeus_autograd::add(
                &be(coeus_autograd::scalar_mul(&ic_disp_loss, 0.5))?,
                &be(coeus_autograd::scalar_mul(&ic_vel_loss, 0.5))?,
            ))?
        } else {
            ic_disp_loss
        };

        // Extract scalar values for scale update
        let data_loss_val = Self::extract_scalar(&data_loss_raw)?;
        let pde_loss_val = Self::extract_scalar(&pde_loss_raw)?;
        let bc_loss_val = Self::extract_scalar(&bc_loss_raw)?;
        let ic_loss_val = Self::extract_scalar(&ic_loss_raw)?;

        loss_scales.update(data_loss_val, pde_loss_val, bc_loss_val, ic_loss_val);

        let eps = 1e-8_f32;
        let data_loss_normalized = be(coeus_autograd::scalar_mul(
            &data_loss_raw,
            1.0 / (loss_scales.data_scale + eps),
        ))?;
        let pde_loss_normalized = be(coeus_autograd::scalar_mul(
            &pde_loss_raw,
            1.0 / (loss_scales.pde_scale + eps),
        ))?;
        let bc_loss_normalized = be(coeus_autograd::scalar_mul(
            &bc_loss_raw,
            1.0 / (loss_scales.bc_scale + eps),
        ))?;
        let ic_loss_normalized = be(coeus_autograd::scalar_mul(
            &ic_loss_raw,
            1.0 / (loss_scales.ic_scale + eps),
        ))?;

        let total_loss = be(coeus_autograd::add(
            &be(coeus_autograd::add(
                &be(coeus_autograd::scalar_mul(
                    &data_loss_normalized,
                    weights.data_weight,
                ))?,
                &be(coeus_autograd::scalar_mul(
                    &pde_loss_normalized,
                    weights.pde_weight,
                ))?,
            ))?,
            &be(coeus_autograd::add(
                &be(coeus_autograd::scalar_mul(
                    &bc_loss_normalized,
                    weights.bc_weight,
                ))?,
                &be(coeus_autograd::scalar_mul(
                    &ic_loss_normalized,
                    weights.ic_weight,
                ))?,
            ))?,
        ))?;

        Ok((
            total_loss,
            data_loss_raw,
            pde_loss_raw,
            bc_loss_raw,
            ic_loss_raw,
        ))
    }

    /// Compute boundary condition loss on the geometry's boundary surface over `[t_lo, t_hi]`.
    ///
    /// Samples points on the actual domain boundary (faces for rectangular,
    /// surface for spherical, lateral wall and caps for cylindrical, exterior
    /// sub-region boundaries for multi-region) and evaluates Dirichlet BC
    /// (`u = 0`) violations.
    ///
    /// The sample follows the per-epoch stream seeded from `(boundary_seed,
    /// epoch)` (see [`per_epoch_boundary_seed`]), so a run is reproducible from
    /// its configuration rather than from whatever the global RNG happened to
    /// draw that epoch.
    pub(crate) fn compute_bc_loss_internal(
        &self,
        epoch: usize,
        t_lo: f32,
        t_hi: f32,
    ) -> KwaversResult<Var<f32, B>> {
        let n_bc_per_face = 100;
        let t_samples = 5;

        let mut rng =
            ChaCha8Rng::seed_from_u64(per_epoch_boundary_seed(self.config.boundary_seed, epoch));
        let (bc_points_x, bc_points_y, bc_points_z, bc_points_t) =
            sample_geometry_boundary_points(
                &self.geometry,
                n_bc_per_face,
                t_samples,
                t_lo,
                t_hi,
                &mut rng,
            );

        let backend = B::default();
        let n = bc_points_x.len();
        let mk = |v: &[f32]| -> KwaversResult<Var<f32, B>> {
            be(Var::new(
                be(coeus_tensor::Tensor::from_slice_on(vec![n, 1], v, &backend))?,
                false,
            ))
        };
        let x_bc = mk(&bc_points_x)?;
        let y_bc = mk(&bc_points_y)?;
        let z_bc = mk(&bc_points_z)?;
        let t_bc = mk(&bc_points_t)?;

        // Evaluate PINN at boundary points
        let u_bc = self.pinn.forward(&x_bc, &y_bc, &z_bc, &t_bc)?;

        // Dirichlet BC: u = 0 on boundary
        be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &u_bc, &u_bc,
        ))?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inverse::pinn::ml::wave_equation_3d::{config::PinnConfig3D, geometry::Geometry3D};
    type TestBackend = coeus_core::MoiraiBackend;

    #[test]
    fn test_training_loss_components() -> KwaversResult<()> {
        let config = PinnConfig3D {
            hidden_layers: vec![8],
            num_collocation_points: 10,
            ..Default::default()
        };
        let geometry = Geometry3D::rectangular(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
        let wave_speed = |_x: f32, _y: f32, _z: f32| {
            kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM as f32
        };

        let mut solver = PinnWave3D::<TestBackend>::new(config, geometry, wave_speed)?;

        let x_data = vec![0.5];
        let y_data = vec![0.5];
        let z_data = vec![0.5];
        let t_data = vec![0.1];
        let u_data = vec![0.0];

        let metrics = solver.train(&x_data, &y_data, &z_data, &t_data, &u_data, None, 3)?;

        assert_eq!((metrics.total_loss.len()), 3);
        assert_eq!((metrics.data_loss.len()), 3);
        assert_eq!((metrics.pde_loss.len()), 3);
        assert_eq!((metrics.bc_loss.len()), 3);
        assert_eq!((metrics.ic_loss.len()), 3);

        assert!(metrics.total_loss.iter().all(|&l| l.is_finite()));
        assert!(metrics.data_loss.iter().all(|&l| l.is_finite()));
        assert!(metrics.pde_loss.iter().all(|&l| l.is_finite()));
        Ok(())
    }

    fn draw(seed: u64, epoch: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = ChaCha8Rng::seed_from_u64(per_epoch_boundary_seed(seed, epoch));
        sample_boundary_points((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 8, 3, &mut rng)
    }

    /// The same `(seed, epoch)` must draw the same boundary points.
    #[test]
    fn same_seed_and_epoch_draw_the_same_points() {
        let (first, _, _, _) = draw(20_260_827, 4);
        let (second, y, z, t) = draw(20_260_827, 4);

        assert!(
            first.len() == 6 * 8 * 3,
            "six faces x n_per_face x t_samples points, got {}",
            first.len()
        );
        assert_eq!(first, second);
        assert_eq!(y.len(), t.len());
        assert_eq!((z.len()), y.len());
        assert_eq!(first.len(), y.len());
    }

    /// Different epochs must draw different points: the per-epoch refresh is
    /// half the reason the sampler is stochastic at all, and a fixed draw would
    /// let the network overfit the boundary sample set instead of the boundary.
    #[test]
    fn different_epochs_draw_different_points() {
        let (first, _, _, _) = draw(7, 0);
        let (second, _, _, _) = draw(7, 1);

        assert_ne!(first, second, "two epochs drew identical boundary points");
    }

    /// Different seeds must draw different points.
    ///
    /// Without this the first test passes against a sampler that ignores the
    /// seed -- the reproducibility claim would hold while the seed controlled
    /// nothing.
    #[test]
    fn different_seeds_draw_different_points() {
        let (first, _, _, _) = draw(1, 3);
        let (second, _, _, _) = draw(2, 3);

        assert_ne!(first, second, "two seeds drew identical boundary points");
    }

    /// The metrics must carry the boundary seed that produced the run.
    #[test]
    fn metrics_report_the_boundary_seed() -> KwaversResult<()> {
        let config = PinnConfig3D {
            hidden_layers: vec![4],
            num_collocation_points: 8,
            boundary_seed: 42,
            ..Default::default()
        };
        let geometry = Geometry3D::rectangular(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
        let wave_speed = |_x: f32, _y: f32, _z: f32| {
            kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM as f32
        };

        let mut solver = PinnWave3D::<TestBackend>::new(config, geometry, wave_speed)?;
        let metrics = solver.train(&[0.5], &[0.5], &[0.5], &[0.1], &[0.0], None, 2)?;

        assert_eq!(metrics.boundary_seed, 42);
        Ok(())
    }

    #[test]
    fn multiregion_samples_exterior_subregion_boundaries_only() {
        let left = Geometry3D::rectangular(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
        let right = Geometry3D::rectangular(1.0, 2.0, 0.0, 1.0, 0.0, 1.0);
        let geom = Geometry3D::MultiRegion {
            regions: vec![(left, 0), (right, 1)],
            interfaces: Vec::new(),
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let (bx, by, bz, bt) = sample_geometry_boundary_points(&geom, 20, 2, 0.25, 0.75, &mut rng);
        assert!(!bx.is_empty());
        for i in 0..bx.len() {
            // Shared internal interface plane x = 1.0 must be excluded.
            assert!(
                (bx[i] - 1.0).abs() > 1e-6,
                "sampled shared internal interface at ({}, {}, {})",
                bx[i],
                by[i],
                bz[i]
            );
            assert!(
                (0.25..=0.75).contains(&bt[i]),
                "BC time {} outside [0.25, 0.75]",
                bt[i]
            );
        }

        // Disjoint sphere + box: every sphere sample must lie on the sphere surface.
        let sphere = Geometry3D::spherical(0.0, 0.0, 0.0, 0.5);
        let far_box = Geometry3D::rectangular(2.0, 3.0, 0.0, 1.0, 0.0, 1.0);
        let union = Geometry3D::MultiRegion {
            regions: vec![(sphere, 0), (far_box, 1)],
            interfaces: Vec::new(),
        };
        let (ux, uy, uz, _) = sample_geometry_boundary_points(&union, 20, 2, 0.0, 1.0, &mut rng);
        assert!(!ux.is_empty());
        for i in 0..ux.len() {
            let (x, y, z) = (f64::from(ux[i]), f64::from(uy[i]), f64::from(uz[i]));
            let r = (x * x + y * y + z * z).sqrt();
            let on_sphere = (r - 0.5).abs() < 1e-4;
            let on_box = (x >= 2.0 - 1e-4 && x <= 3.0 + 1e-4)
                && (y >= -1e-4 && y <= 1.0 + 1e-4)
                && (z >= -1e-4 && z <= 1.0 + 1e-4);
            assert!(
                on_sphere || on_box,
                "point ({x}, {y}, {z}) not on union boundary"
            );
        }
    }
}
