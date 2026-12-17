use super::SourceHandler;
use kwavers_grid::Grid;
use kwavers_source::{velocity_source_scale, SourceMode};

pub(crate) trait Array3ValueAccess {
    fn at(&self, i: usize, j: usize, k: usize) -> f64;
}

impl Array3ValueAccess for leto::Array3<f64> {
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self[[i, j, k]]
    }
}

impl SourceHandler {
    /// Precompute k-Wave-compatible per-source-point velocity-source scale
    /// factors `2·c₀·Δt/Δα` for each spatial axis α.
    ///
    /// **Theorem (Cox, Beard, Treeby — IEEE IUS 2018, k-Wave additive source
    /// scaling).** For an additive velocity source on a leapfrog grid the
    /// per-step injection that reproduces the canonical analytical mass-flow
    /// boundary condition is
    ///
    /// ```text
    ///   u_α(t_n) ← u_α(t_n) + F⁻¹{ κ · F{ (2·c₀(x_s)·Δt/Δα) · u_α^src(x_s, t_n) } }
    /// ```
    ///
    /// where `c₀(x_s)` is the per-source-point sound speed, `Δα` is the grid
    /// spacing along the injection axis, and `κ` is the k-space source
    /// correction, which the PSTD solver applies afterwards as a spectral filter
    /// on the whole scaled source field (#1565). This matches
    /// `kwave/solvers/kspace_solver.py:533`
    /// (`scale = 2 * c0_src * self.dt / di`) and the C++ k-Wave binary's
    /// `velocity_source_input` term.
    ///
    /// `Dirichlet` mode is normalised differently (replacement, not addition),
    /// so its scale is fixed at 1.0 and the user-supplied signal is treated
    /// as the velocity value itself.
    ///
    /// On a degenerate axis (`grid.dα == 0` is impossible here, but
    /// `grid.nα == 1` means there is no propagation along α), the per-axis
    /// scale is still computed and applied; the velocity field along that
    /// axis is simply zero everywhere so the multiplication is a no-op.
    pub(crate) fn prepare_velocity_source_scaling(
        &mut self,
        grid: &Grid,
        c0: &impl Array3ValueAccess,
        dt: f64,
    ) -> kwavers_core::error::KwaversResult<()> {
        if self.u_indices.is_empty() {
            self.u_scale_x.clear();
            self.u_scale_y.clear();
            self.u_scale_z.clear();
            return Ok(());
        }

        self.velocity_scale_dt = Some(dt);
        let dx = grid.dx;
        let dy = grid.dy;
        let dz = grid.dz;
        let n = self.u_indices.len();
        self.u_scale_x = Vec::with_capacity(n);
        self.u_scale_y = Vec::with_capacity(n);
        self.u_scale_z = Vec::with_capacity(n);

        for (row, &(i, j, k, weight)) in self.u_indices.iter().enumerate() {
            let c0_val = c0.at(i, j, k);
            let mode = self.source.u_mode;
            let (sx, sy, sz) = (
                velocity_source_scale(c0_val, dt, dx, mode),
                velocity_source_scale(c0_val, dt, dy, mode),
                velocity_source_scale(c0_val, dt, dz, mode),
            );
            if let Some(tone) = &self.source.u_tone {
                let safe = [sx, sy, sz]
                    .into_iter()
                    .zip(tone.row_amplitude_bounds(row))
                    .all(|(scale, bound)| {
                        let scaled_weight = scale * weight;
                        scaled_weight.is_finite() && (scaled_weight * bound).is_finite()
                    });
                if !safe {
                    return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                        "scaled velocity tone cannot be represented at [{i}, {j}, {k}]"
                    )));
                }
            }
            self.u_scale_x.push(sx);
            self.u_scale_y.push(sy);
            self.u_scale_z.push(sz);
        }
        Ok(())
    }

    /// Precompute k-Wave compatible pressure source scaling for mass (rho) and pressure updates.
    ///
    /// This mirrors `scale_source_terms` in k-Wave for additive/dirichlet modes on a uniform grid.
    pub(crate) fn prepare_pressure_source_scaling(
        &mut self,
        grid: &Grid,
        c0: &impl Array3ValueAccess,
        dt: f64,
    ) {
        if self.p_indices.is_empty() {
            self.p_scale_rho.clear();
            self.p_scale_p.clear();
            return;
        }

        let mut dim_count = 0usize;
        if grid.nx > 1 {
            dim_count += 1;
        }
        if grid.ny > 1 {
            dim_count += 1;
        }
        if grid.nz > 1 {
            dim_count += 1;
        }
        let n_dim = if dim_count == 0 {
            1.0
        } else {
            dim_count as f64
        };

        let dx = grid.dx;

        self.p_scale_rho = Vec::with_capacity(self.p_indices.len());
        self.p_scale_p = Vec::with_capacity(self.p_indices.len());

        for &(i, j, k, _weight) in &self.p_indices {
            let c0_val = c0.at(i, j, k);
            let (scale_rho, scale_p) = match self.source.p_mode {
                SourceMode::Dirichlet => {
                    let rho_scale = 1.0 / (n_dim * c0_val * c0_val);
                    (rho_scale, 1.0)
                }
                SourceMode::Additive | SourceMode::AdditiveNoCorrection => {
                    // When the pressure field is split across N densities,
                    // each density receives the per-component mass source.
                    // Conversion to total pressure cancels the factor 1/N.
                    let rho_scale = 2.0 * dt / (n_dim * c0_val * dx);
                    let p_scale = 2.0 * dt * c0_val / dx;
                    (rho_scale, p_scale)
                }
            };

            self.p_scale_rho.push(scale_rho);
            self.p_scale_p.push(scale_p);
        }
    }
}
