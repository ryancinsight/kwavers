use super::super::numerics::scale;
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;
use kwavers_core::error::KwaversResult;
use kwavers_core::time::steps_covering;
use log::info;

impl NonlinearElasticWaveSolver {
    /// Propagate nonlinear elastic waves through time.
    ///
    /// Simulation time is chosen as the minimum of:
    /// - Domain crossing time: `t_domain ~ L / c`
    /// - Shock formation time: `t_shock ~ u_ref / (c β |∇u|)`
    ///
    /// scaled by a regime-dependent fraction, then clamped to at least one step.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn propagate_waves(
        &self,
        initial_displacement: &leto::Array3<f64>,
    ) -> KwaversResult<Vec<NonlinearElasticWaveField>> {
        let max_abs_u = initial_displacement
            .iter()
            .fold(0.0f64, |m, &x| m.max(x.abs()));
        let dt = self.calculate_time_step_for_amplitude(max_abs_u);
        let domain_time = (self.grid.nx as f64 * self.grid.dx) / self.shear_wave_speed;

        let mut max_grad_init = 0.0f64;
        if self.grid.nx >= 3 {
            let inv_2dx = 1.0 / (2.0 * self.grid.dx);
            for k in 0..self.grid.nz {
                for j in 0..self.grid.ny {
                    for i in 1..(self.grid.nx - 1) {
                        let grad = (initial_displacement[[i + 1, j, k]]
                            - initial_displacement[[i - 1, j, k]])
                        .abs()
                            * inv_2dx;
                        if grad.is_finite() && grad > max_grad_init {
                            max_grad_init = grad;
                        }
                    }
                }
            }
        }

        let beta = self.config.nonlinearity_parameter.abs();
        let u_ref = 1e-3;
        let t_shock = if beta > 0.0 && max_grad_init > 0.0 {
            (u_ref / (self.shear_wave_speed * beta * max_grad_init)).max(dt)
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

        let mut simulation_time = domain_time.min(frac * t_shock).max(dt);
        if self.attenuation_np_per_m >= 1.0 {
            simulation_time = simulation_time.max(10.0 * domain_time);
        }

        let n_steps = (steps_covering(simulation_time, dt) as usize).max(2);
        let show_progress = std::env::var("KWAVERS_NLSWE_PROGRESS").is_ok();
        if show_progress {
            info!(
                "Nonlinear elastic wave propagation: {} steps, dt = {:.2e} s",
                n_steps, dt
            );
        }

        let (nx, ny, nz) = self.grid.dimensions();
        let mut field = NonlinearElasticWaveField::new(nx, ny, nz, self.config.n_harmonics);

        field.u_fundamental.assign(initial_displacement);
        field.u_fundamental_prev.assign(initial_displacement);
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
