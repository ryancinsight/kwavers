use super::SourceHandler;
use kwavers_core::error::KwaversResult;
use kwavers_source::SourceMode;
use leto::Array3 as LetoArray3;

pub(crate) trait Array3Read {
    fn at(&self, i: usize, j: usize, k: usize) -> f64;
}

pub(crate) trait Array3Write: Array3Read {
    fn add_or_set(&mut self, i: usize, j: usize, k: usize, value: f64, mode: SourceMode);
}

impl Array3Read for LetoArray3<f64> {
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self[[i, j, k]]
    }
}

impl Array3Write for LetoArray3<f64> {
    fn add_or_set(&mut self, i: usize, j: usize, k: usize, value: f64, mode: SourceMode) {
        match mode {
            SourceMode::Additive | SourceMode::AdditiveNoCorrection => self[[i, j, k]] += value,
            SourceMode::Dirichlet => self[[i, j, k]] = value,
        }
    }
}

impl SourceHandler {
    /// Apply initial conditions to fields.
    pub(crate) fn apply_initial_conditions(
        &self,
        p: &mut LetoArray3<f64>,
        rho: &mut impl Array3Write,
        c0: &impl Array3Read,
        ux: &mut LetoArray3<f64>,
        uy: &mut LetoArray3<f64>,
        uz: &mut LetoArray3<f64>,
    ) {
        if let Some(p0) = &self.source.p0 {
            for (dst, src) in p
                .as_slice_mut()
                .expect("FDTD pressure field must be contiguous")
                .iter_mut()
                .zip(p0.iter())
            {
                *dst = *src;
            }
            let [nx, ny, nz] = p.shape();
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let p_cell = p0[[i, j, k]];
                        let c0_cell = c0.at(i, j, k);
                        rho.add_or_set(
                            i,
                            j,
                            k,
                            p_cell / (c0_cell * c0_cell),
                            SourceMode::Dirichlet,
                        );
                    }
                }
            }
        }

        if let Some((ux0, uy0, uz0)) = &self.source.u0 {
            for (dst, src) in ux
                .as_slice_mut()
                .expect("FDTD velocity-x field must be contiguous")
                .iter_mut()
                .zip(ux0.iter())
            {
                *dst = *src;
            }
            for (dst, src) in uy
                .as_slice_mut()
                .expect("FDTD velocity-y field must be contiguous")
                .iter_mut()
                .zip(uy0.iter())
            {
                *dst = *src;
            }
            for (dst, src) in uz
                .as_slice_mut()
                .expect("FDTD velocity-z field must be contiguous")
                .iter_mut()
                .zip(uz0.iter())
            {
                *dst = *src;
            }
        }
    }

    /// Inject pressure source directly into pressure field (for FDTD).
    ///
    /// Additive injection uses the unsplit pressure scale `2·dt·c₀/dx`.
    /// Dirichlet injection replaces the pressure with the weighted signal.
    pub fn inject_pressure_source(&self, time_index: usize, p: &mut LetoArray3<f64>) {
        if let Some(signal) = &self.source.p_signal {
            if time_index < signal.shape()[1] {
                let mode = self.source.p_mode;
                let is_scalar_signal = signal.shape()[0] == 1 && (self.p_indices.len()) > 1;

                for (idx, &(i, j, k, weight)) in self.p_indices.iter().enumerate() {
                    let val = if is_scalar_signal {
                        signal[[0, time_index]]
                    } else {
                        signal[[idx, time_index]]
                    };
                    let scale = self.p_scale_p.get(idx).copied().unwrap_or(1.0);
                    let p_val = weight * val * scale;

                    match mode {
                        SourceMode::Additive | SourceMode::AdditiveNoCorrection => {
                            p[[i, j, k]] += p_val;
                        }
                        SourceMode::Dirichlet => {
                            p[[i, j, k]] = p_val;
                        }
                    }
                }
            }
        }
    }

    /// Add pressure source into a destination array (for k-space source correction workflows).
    pub fn add_pressure_source_into(&self, time_index: usize, dest: &mut LetoArray3<f64>) {
        if let Some(signal) = &self.source.p_signal {
            if time_index < signal.shape()[1] {
                let mode = self.source.p_mode;
                let is_scalar_signal = signal.shape()[0] == 1 && (self.p_indices.len()) > 1;

                for (idx, &(i, j, k, weight)) in self.p_indices.iter().enumerate() {
                    let val = if is_scalar_signal {
                        signal[[0, time_index]]
                    } else {
                        signal[[idx, time_index]]
                    };
                    let scale = self.p_scale_p.get(idx).copied().unwrap_or(1.0);
                    let p_val = weight * val * scale;

                    match mode {
                        SourceMode::Additive | SourceMode::AdditiveNoCorrection => {
                            dest[[i, j, k]] += p_val;
                        }
                        SourceMode::Dirichlet => {
                            dest[[i, j, k]] = p_val;
                        }
                    }
                }
            }
        }
    }

    /// Add pressure source into a density/mass destination array (rho).
    ///
    /// Returns `true` when at least one non-zero value was written (or a
    /// Dirichlet override was applied), letting callers skip spectral filtering
    /// and split-density accumulation on quiescent timesteps.
    pub(crate) fn add_pressure_source_into_density(
        &self,
        time_index: usize,
        dest: &mut impl Array3Write,
    ) -> bool {
        let mut wrote = false;
        if let Some(signal) = &self.source.p_signal {
            if time_index < signal.shape()[1] {
                let mode = self.source.p_mode;
                let is_scalar_signal = signal.shape()[0] == 1 && (self.p_indices.len()) > 1;

                for (idx, &(i, j, k, weight)) in self.p_indices.iter().enumerate() {
                    let val = if is_scalar_signal {
                        signal[[0, time_index]]
                    } else {
                        signal[[idx, time_index]]
                    };
                    let scale = self.p_scale_rho.get(idx).copied().unwrap_or(0.0);
                    let rho_val = weight * val * scale;

                    if rho_val != 0.0 || mode == SourceMode::Dirichlet {
                        dest.add_or_set(i, j, k, rho_val, mode);
                        wrote = true;
                    }
                }
            }
        }
        wrote
    }

    /// Enforce Dirichlet pressure source on the split density components before
    /// the equation of state, matching k-Wave's `addPressureSource` ordering
    /// (`rhox = rhoy = rhoz = p_source / (n_dim · c₀²)` prior to `computePressure`).
    ///
    /// In a lossless linear medium this produces the same pressure at the source
    /// nodes as setting `p` post-EOS; in an absorbing or nonlinear medium the EOS
    /// loss/dispersion terms depend on the overridden split density, so setting
    /// density pre-EOS is required for k-Wave parity.
    pub(crate) fn enforce_density_dirichlet(
        &self,
        time_index: usize,
        rhox: &mut impl Array3Write,
        mut rhoy: Option<&mut impl Array3Write>,
        mut rhoz: Option<&mut impl Array3Write>,
    ) {
        if self.source.p_mode != SourceMode::Dirichlet {
            return;
        }

        if let Some(signal) = &self.source.p_signal {
            if time_index < signal.shape()[1] {
                let is_scalar_signal = signal.shape()[0] == 1 && (self.p_indices.len()) > 1;

                for (idx, &(i, j, k, weight)) in self.p_indices.iter().enumerate() {
                    let val = if is_scalar_signal {
                        signal[[0, time_index]]
                    } else {
                        signal[[idx, time_index]]
                    };
                    let scale = self.p_scale_rho.get(idx).copied().unwrap_or(0.0);
                    let rho_val = weight * val * scale;
                    rhox.add_or_set(i, j, k, rho_val, SourceMode::Dirichlet);
                    if let Some(ry) = rhoy.as_deref_mut() {
                        ry.add_or_set(i, j, k, rho_val, SourceMode::Dirichlet);
                    }
                    if let Some(rz) = rhoz.as_deref_mut() {
                        rz.add_or_set(i, j, k, rho_val, SourceMode::Dirichlet);
                    }
                }
            }
        }
    }

    /// Enforce Dirichlet pressure source after field updates.
    pub fn enforce_pressure_dirichlet(&self, time_index: usize, p: &mut LetoArray3<f64>) {
        if self.source.p_mode != SourceMode::Dirichlet {
            return;
        }

        if let Some(signal) = &self.source.p_signal {
            if time_index < signal.shape()[1] {
                let is_scalar_signal = signal.shape()[0] == 1 && (self.p_indices.len()) > 1;

                for (idx, &(i, j, k, weight)) in self.p_indices.iter().enumerate() {
                    let val = if is_scalar_signal {
                        signal[[0, time_index]]
                    } else {
                        signal[[idx, time_index]]
                    };
                    let scale = self.p_scale_p.get(idx).copied().unwrap_or(1.0);
                    p[[i, j, k]] = weight * val * scale;
                }
            }
        }
    }

    /// Inject force source (velocity source) into velocity fields.
    ///
    /// Adds (or, in `Dirichlet` mode, writes) `scale · weight · u_src(t)` at
    /// each source point, with the k-Wave additive scale `2·c₀·Δt/Δα`. No k-space
    /// source correction is applied here: it is a spectral filter on the whole
    /// source field, not a per-voxel weight, so the PSTD solver injects into a
    /// zeroed scratch field and filters that (#1565; k-Wave
    /// `real(ifftn(source_kappa .* fftn(source_mat)))`).
    ///
    /// # Errors
    /// Returns an error if an active procedural tone has a nonfinite phase.
    pub fn inject_force_source(
        &self,
        time_index: usize,
        dt: f64,
        ux: &mut LetoArray3<f64>,
        uy: &mut LetoArray3<f64>,
        uz: &mut LetoArray3<f64>,
    ) -> KwaversResult<()> {
        if let Some(tone) = &self.source.u_tone {
            let time = aequitas::systems::si::quantities::Time::from_base(time_index as f64 * dt);
            if let Some(frame) = tone.frame(time_index, time)? {
                self.inject_velocity_rows(|row| frame.row(row), ux, uy, uz);
            }
        } else if let Some(signal) = &self.source.u_signal {
            if time_index < signal.shape()[2] {
                let broadcast = signal.shape()[1] == 1;
                self.inject_velocity_rows(
                    |row| {
                        let row = if broadcast { 0 } else { row };
                        [
                            signal[[0, row, time_index]],
                            signal[[1, row, time_index]],
                            signal[[2, row, time_index]],
                        ]
                    },
                    ux,
                    uy,
                    uz,
                );
            }
        }
        Ok(())
    }

    fn inject_velocity_rows(
        &self,
        row: impl Fn(usize) -> [f64; 3],
        ux: &mut LetoArray3<f64>,
        uy: &mut LetoArray3<f64>,
        uz: &mut LetoArray3<f64>,
    ) {
        let mode = self.source.u_mode;
        let has_scale = !self.u_scale_x.is_empty();
        for (idx, &(i, j, k, weight)) in self.u_indices.iter().enumerate() {
            let [sx, sy, sz] = if has_scale {
                [
                    self.u_scale_x[idx],
                    self.u_scale_y[idx],
                    self.u_scale_z[idx],
                ]
            } else {
                [1.0; 3]
            };
            let [x, y, z] = row(idx);
            let pos = [i, j, k];
            let [x, y, z] = [sx * weight * x, sy * weight * y, sz * weight * z];
            match mode {
                SourceMode::Additive | SourceMode::AdditiveNoCorrection => {
                    ux[pos] += x;
                    uy[pos] += y;
                    uz[pos] += z;
                }
                SourceMode::Dirichlet => {
                    if self.u_active_components[0] {
                        ux[pos] = x;
                    }
                    if self.u_active_components[1] {
                        uy[pos] = y;
                    }
                    if self.u_active_components[2] {
                        uz[pos] = z;
                    }
                }
            }
        }
    }
}
