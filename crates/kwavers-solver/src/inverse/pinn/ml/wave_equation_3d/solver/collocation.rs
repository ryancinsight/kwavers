use super::core::PinnWave3D;
use crate::inverse::pinn::be;
use crate::inverse::pinn::ml::wave_equation_3d::config::PinnConfig3D;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Collocation coordinate tensors `(x, y, z, t)`, each leaf `Var<f32,B>` `[n_points, 1]`.
#[allow(clippy::type_complexity)] // 4 independent coordinate tensors, no cohesive grouping
type CollocationTensors<B> = (Var<f32, B>, Var<f32, B>, Var<f32, B>, Var<f32, B>);

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnWave3D<B>
where
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    /// Time window `[t_min, t_max]` the PDE collocation points must span for
    /// training data observed at times `t_data` (#1463).
    ///
    /// The residual is enforced over the physical time range the data cover,
    /// not a normalised `[0, 1]`: a solver trained on microsecond-scale data
    /// would otherwise place almost every collocation point after the last
    /// observation. An empty, single-instant or non-finite range falls back to
    /// the unit window.
    pub(crate) fn collocation_time_window(t_data: &[f32]) -> (f64, f64) {
        let (t_min, t_max) = t_data
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        if t_min.is_finite() && t_max.is_finite() && t_max > t_min {
            (f64::from(t_min), f64::from(t_max))
        } else {
            (0.0, 1.0)
        }
    }

    /// Generate collocation points spanning the physical time interval `[t_min, t_max]`.
    pub(crate) fn generate_collocation_points_in_time(
        &self,
        config: &PinnConfig3D,
        t_min: f64,
        t_max: f64,
    ) -> KwaversResult<CollocationTensors<B>> {
        let n_points = config.num_collocation_points;
        let mut x_points = Vec::with_capacity(n_points);
        let mut y_points = Vec::with_capacity(n_points);
        let mut z_points = Vec::with_capacity(n_points);
        let mut t_points = Vec::with_capacity(n_points);

        let (x_min, x_max, y_min, y_max, z_min, z_max) = self.geometry.bounding_box();
        let t_span = (t_max - t_min).max(0.0);

        // Seeded rather than drawn from the global generator, so a run is
        // reproducible from its configuration. ChaCha rather than `StdRng` because
        // `StdRng`'s algorithm is documented as free to change between
        // `rand` releases, which would silently invalidate every seed ever
        // recorded; the workspace's other seeded samplers use `ChaCha8Rng`.
        let mut rng = ChaCha8Rng::seed_from_u64(config.collocation_seed);

        for _ in 0..n_points {
            let x = x_min + (x_max - x_min) * rng.gen::<f64>();
            let y = y_min + (y_max - y_min) * rng.gen::<f64>();
            let z = z_min + (z_max - z_min) * rng.gen::<f64>();
            let t = t_min + t_span * rng.gen::<f64>();

            if self.geometry.contains(x, y, z) {
                x_points.push(x as f32);
                y_points.push(y as f32);
                z_points.push(z as f32);
                t_points.push(t as f32);
            }
        }

        if x_points.is_empty() {
            let (x, y, z) = self.geometry.interior_point();
            x_points.push(x as f32);
            y_points.push(y as f32);
            z_points.push(z as f32);
            t_points.push(0.0);
        }

        let backend = B::default();
        let n = x_points.len();
        let mk = |v: &[f32]| -> KwaversResult<Var<f32, B>> {
            be(Var::new(
                be(coeus_tensor::Tensor::from_slice_on(vec![n, 1], v, &backend))?,
                false,
            ))
        };

        Ok((
            mk(&x_points)?,
            mk(&y_points)?,
            mk(&z_points)?,
            mk(&t_points)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inverse::pinn::ml::wave_equation_3d::geometry::Geometry3D;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_core::error::{KwaversError, KwaversResult, SystemError};
    type TestBackend = coeus_core::MoiraiBackend;

    #[test]
    fn test_collocation_points_generation() -> KwaversResult<()> {
        let config = PinnConfig3D {
            num_collocation_points: 50,
            ..Default::default()
        };
        let geometry = Geometry3D::rectangular(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
        let wave_speed = |_x: f32, _y: f32, _z: f32| SOUND_SPEED_WATER_SIM as f32;

        let solver = PinnWave3D::<TestBackend>::new(config.clone(), geometry, wave_speed)?;

        let (x_colloc, y_colloc, z_colloc, t_colloc) =
            solver.generate_collocation_points_in_time(&config, 0.0, 1.0)?;

        let n_generated = match x_colloc.tensor.shape() {
            [n, _] => *n,
            dims => {
                return Err(KwaversError::System(SystemError::InvalidOperation {
                    operation: "generate_collocation_points".to_string(),
                    reason: format!("Expected 2D tensor shape, got dims {dims:?}"),
                }));
            }
        };
        assert!(n_generated > 0 && n_generated <= config.num_collocation_points);
        for (name, var) in [
            ("y_colloc", &y_colloc),
            ("z_colloc", &z_colloc),
            ("t_colloc", &t_colloc),
        ] {
            let n = match var.tensor.shape() {
                [n, _] => *n,
                dims => {
                    return Err(KwaversError::System(SystemError::InvalidOperation {
                        operation: "generate_collocation_points".to_string(),
                        reason: format!("Expected 2D tensor shape for {name}, got dims {dims:?}"),
                    }));
                }
            };
            assert_eq!(n, n_generated);
        }
        Ok(())
    }

    #[test]
    fn test_collocation_points_spherical_geometry() -> KwaversResult<()> {
        let config = PinnConfig3D {
            num_collocation_points: 100,
            ..Default::default()
        };
        let geometry = Geometry3D::spherical(0.5, 0.5, 0.5, 0.3);
        let wave_speed = |_x: f32, _y: f32, _z: f32| SOUND_SPEED_WATER_SIM as f32;

        let solver = PinnWave3D::<TestBackend>::new(config.clone(), geometry, wave_speed)?;

        let (x_colloc, _y_colloc, _z_colloc, _t_colloc) =
            solver.generate_collocation_points_in_time(&config, 0.0, 1.0)?;

        let n_generated = match x_colloc.tensor.shape() {
            [n, _] => *n,
            dims => {
                return Err(KwaversError::System(SystemError::InvalidOperation {
                    operation: "generate_collocation_points".to_string(),
                    reason: format!("Expected 2D tensor shape, got dims {dims:?}"),
                }));
            }
        };
        assert!(n_generated > 0);
        assert!(n_generated < config.num_collocation_points);
        Ok(())
    }

    /// #1463: points must span the physical window of the data, not `[0, 1]`.
    #[test]
    fn collocation_times_span_the_physical_window() -> KwaversResult<()> {
        let config = PinnConfig3D {
            num_collocation_points: 200,
            ..Default::default()
        };
        let geometry = Geometry3D::rectangular(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
        let wave_speed = |_x: f32, _y: f32, _z: f32| SOUND_SPEED_WATER_SIM as f32;
        let solver = PinnWave3D::<TestBackend>::new(config.clone(), geometry, wave_speed)?;

        let t_data = [2.0e-6_f32, 5.0e-6, 3.5e-6];
        let (t_min, t_max) = PinnWave3D::<TestBackend>::collocation_time_window(&t_data);
        assert_eq!(
            (t_min, t_max),
            (f64::from(2.0e-6_f32), f64::from(5.0e-6_f32))
        );

        let (_, _, _, t_colloc) =
            solver.generate_collocation_points_in_time(&config, t_min, t_max)?;
        let t = t_colloc.tensor.as_slice();
        assert!(!t.is_empty());
        assert!(t
            .iter()
            .all(|&v| (t_min as f32..=t_max as f32).contains(&v)));
        Ok(())
    }

    /// A degenerate data range falls back to the unit window.
    #[test]
    fn degenerate_data_range_falls_back_to_unit_window() {
        type S = PinnWave3D<TestBackend>;
        assert_eq!(S::collocation_time_window(&[]), (0.0, 1.0));
        assert_eq!(S::collocation_time_window(&[0.1]), (0.0, 1.0));
        assert_eq!(S::collocation_time_window(&[f32::NAN, 0.2]), (0.0, 1.0));
    }
}
