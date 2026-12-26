use super::NonlinearElasticWaveSolver;

impl NonlinearElasticWaveSolver {
    /// Calculate stable time step using CFL condition (amplitude = max_strain * 1e-3).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn calculate_time_step(&self) -> f64 {
        self.calculate_time_step_for_amplitude(self.config.max_strain * 1e-3)
    }

    /// Calculate stable time step for given amplitude.
    ///
    /// ## CFL condition for nonlinear waves
    /// `dt ≤ CFL * Δx / c_max`,  where `c_max = c(1 + β |u| / u_ref)`.
    ///
    /// `max_dt` can only shorten the step that this and the diffusion limit
    /// of the artificial dissipation allow.
    pub(super) fn calculate_time_step_for_amplitude(&self, max_abs_u: f64) -> f64 {
        let c = self.shear_wave_speed;
        let beta = self.config.nonlinearity_parameter.abs();
        let u_ref = 1e-3;
        // The fundamental is stable up to about twice this. A longer step costs
        // accuracy: with 16 cells per wavelength the second-harmonic error is
        // 37 % at 0.45 and 34 % at 0.225, and shorter steps gain nothing more.
        let cfl = 0.225;

        let max_u_over_ref = (max_abs_u / u_ref).max(0.0);
        let max_speed = c * beta.mul_add(max_u_over_ref, 1.0);
        let dt_cfl = cfl * self.grid.dx / max_speed.max(f64::EPSILON);

        // The fundamental transports along x. The second and higher orders
        // also use a 3-D leapfrog stencil. Keep the Courant number below
        // 0.225 on each axis, so the sum of its squares is at most 0.152.
        let dt = if self.config.enable_harmonics {
            dt_cfl.min(cfl * self.grid.dy.min(self.grid.dz) / c)
        } else {
            dt_cfl
        };
        // The artificial dissipation is one explicit diffusion step per march
        // step, with ν = coefficient · c. Up to 2νΔt = Δx² it raises no extremum.
        let viscosity = self.config.dissipation_coeff.max(0.0) * c;
        let dt_diffusion = 0.5 * self.grid.dx * self.grid.dx / viscosity;

        dt.min(dt_diffusion)
            .min(self.config.max_dt)
            .max(f64::EPSILON)
    }
}
