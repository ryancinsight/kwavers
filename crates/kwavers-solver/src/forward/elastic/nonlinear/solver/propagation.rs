use super::super::numerics::{flat, scale};
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_core::time::steps_covering;
use log::info;

impl NonlinearElasticWaveSolver {
    /// Propagate nonlinear elastic waves through time.
    ///
    /// Simulation time is chosen as the minimum of:
    /// - Domain crossing time: `t_domain ~ L / c`
    /// - Shock formation time: `t_shock ~ u_ref / (c β |∇u|)`
    ///
    /// scaled by a regime-dependent fraction. The step is the largest one within
    /// the stability limits and `max_dt` that divides this time, so a run
    /// ends on it: at 0.95 of the shock formation time, not up to a step past it.
    ///
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if a displacement is not finite.
    pub fn propagate_waves(
        &self,
        initial_displacement: &leto::Array3<f64>,
    ) -> KwaversResult<Vec<NonlinearElasticWaveField>> {
        if let Some(u) = initial_displacement.iter().find(|u| !u.is_finite()) {
            return Err(KwaversError::InvalidInput(format!(
                "initial displacement must be finite, got {u}"
            )));
        }
        let max_abs_u = initial_displacement
            .iter()
            .fold(0.0f64, |m, &x| m.max(x.abs()));
        let dt_stable = self.calculate_time_step_for_amplitude(max_abs_u);
        let domain_time = (self.grid.nx as f64 * self.grid.dx) / self.shear_wave_speed;

        let (nx, ny, nz) = self.grid.dimensions();
        let mut field = NonlinearElasticWaveField::new(nx, ny, nz, self.config.n_harmonics);
        field.u_fundamental.assign(initial_displacement);
        field.u_fundamental_prev.assign(initial_displacement);

        // Largest central x-slope, from the planes on either side of each one.
        let plane = ny * nz;
        let initial = flat(&field.u_fundamental);
        let inv_2dx = 1.0 / (2.0 * self.grid.dx);
        let max_grad_init = initial
            .iter()
            .zip(initial.iter().skip(2 * plane))
            .map(|(before, after)| (after - before).abs() * inv_2dx)
            .filter(|slope| slope.is_finite())
            .fold(0.0f64, f64::max);

        let beta = self.config.nonlinearity_parameter.abs();
        let u_ref = 1e-3;
        let t_shock = if beta > 0.0 && max_grad_init > 0.0 {
            (u_ref / (self.shear_wave_speed * beta * max_grad_init)).max(dt_stable)
        } else {
            f64::INFINITY
        };

        let frac = if max_abs_u >= 1.0e-3 && (beta >= 0.05 || max_abs_u >= 2.0e-3) {
            0.95
        } else if beta >= 0.05 {
            0.30
        } else if beta >= 0.01 {
            0.20
        } else {
            0.05
        };

        let mut simulation_time = domain_time.min(frac * t_shock).max(dt_stable);
        if self.attenuation_np_per_m >= 1.0 {
            simulation_time = simulation_time.max(10.0 * domain_time);
        }

        let n_steps = (steps_covering(simulation_time, dt_stable) as usize).max(2);
        let dt = simulation_time / n_steps as f64;
        let show_progress = std::env::var("KWAVERS_NLSWE_PROGRESS").is_ok();
        if show_progress {
            info!(
                "Nonlinear elastic wave propagation: {} steps, dt = {:.2e} s",
                n_steps, dt
            );
        }

        if self.config.enable_harmonics {
            self.start_harmonics(&mut field, dt);
        }

        // At most 50 snapshots, besides the first and the last. Each holds two
        // time levels of every order.
        let mut history = vec![field.clone()];
        let save_stride = n_steps.div_ceil(50);

        for step in 0..n_steps {
            self.time_step(&mut field, dt);
            field.time = (step as f64 + 1.0) * dt;

            if (step + 1) % save_stride == 0 {
                history.push(field.clone());
                if show_progress {
                    info!("Step {}/{}, time = {:.2e} s", step, n_steps, field.time);
                }
            }
        }

        let needs_final_sample = match history.last() {
            None => true,
            Some(last) => (last.time - field.time).abs() > f64::EPSILON,
        };
        if needs_final_sample {
            history.push(field.clone());
        }

        Ok(history)
    }

    /// Single time step of nonlinear wave propagation.
    fn time_step(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        self.update_fundamental_frequency(field, dt);

        if self.config.enable_harmonics {
            self.generate_harmonics(field, dt);
        }

        if self.attenuation_np_per_m > 0.0 {
            let decay = (-self.attenuation_np_per_m * self.shear_wave_speed * dt).exp();
            scale(&mut field.u_fundamental, decay);
            scale(&mut field.u_fundamental_prev, decay);
            if self.config.enable_harmonics {
                scale(&mut field.u_second, decay);
                scale(&mut field.u_second_prev, decay);
                for u in field
                    .u_harmonics
                    .iter_mut()
                    .chain(&mut field.u_harmonics_prev)
                {
                    scale(u, decay);
                }
            }
        }
    }
}
