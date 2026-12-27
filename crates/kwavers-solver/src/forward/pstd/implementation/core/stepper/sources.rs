//! Pressure and velocity source injection for `PSTDSolver`.

use super::super::orchestrator::PSTDSolver;
use super::ops::{
    add_density_source_components, add_masked_source_term, filter_real_field_in_place,
    scale_real_field,
};
use crate::geometry::SolverGeometry;
use aequitas::systems::si::{quantities::Time, units::Second};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_source::{SourceField, SourceInjectionMode};

impl PSTDSolver {
    /// Apply pressure sources.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn apply_pressure_sources(
        &mut self,
        time_index: usize,
        dt: f64,
    ) -> KwaversResult<()> {
        let p_mode = self.source_handler.pressure_mode();
        let mut has_sources = false;
        let source_gain = self.source_gain;
        let shifted_time_index = {
            let shift = self.source_time_shift_samples;
            if shift >= 0 {
                time_index.saturating_add(shift as usize)
            } else {
                time_index.saturating_sub((-shift) as usize)
            }
        };

        let mut dpx_zeroed = false;
        if self
            .source_handler
            .has_pressure_source_at(shifted_time_index)
        {
            self.dpx.fill(0.0);
            dpx_zeroed = true;
            if self
                .source_handler
                .add_pressure_source_into_density(shifted_time_index, &mut self.dpx)
            {
                if source_gain != 1.0 {
                    scale_real_field(&mut self.dpx, source_gain);
                }
                has_sources = true;
            }
        }

        // mass_source_scale = 2·Δt / (N·c₀·Δx_min) converts Pa → density source rate.
        let t = shifted_time_index as f64 * dt;
        let mass_source_scale = self.mass_source_scale;

        for (idx, (source, mask)) in self.dynamic_sources.iter().enumerate() {
            // Skip non-pressure sources before sampling: `amplitude` may be
            // stateful, and velocity sources are sampled in
            // `apply_dynamic_velocity_sources` — evaluating it here as well
            // called it twice per step for velocity sources (#1243).
            if source.source_type() != SourceField::Pressure {
                continue;
            }
            let mode = self.source_injection_modes[idx];
            if let Some(temporal) = self.temporal_sources[idx].as_mut() {
                if p_mode == kwavers_source::SourceMode::Dirichlet {
                    return Err(KwaversError::FeatureNotAvailable(
                        "PSTD temporal channels cannot mix with grid pressure Dirichlet mode"
                            .to_owned(),
                    ));
                }
                let scale = match mode {
                    SourceInjectionMode::Additive { scale } => scale,
                    SourceInjectionMode::Boundary => 1.0,
                };
                if temporal.sample(source.as_ref(), Time::from_unit::<Second>(t))? {
                    if !dpx_zeroed {
                        self.dpx.fill(0.0);
                        dpx_zeroed = true;
                    }
                    temporal.add_into(&mut self.dpx, scale * mass_source_scale * source_gain);
                    has_sources = true;
                }
                continue;
            }
            let amp = source.amplitude(t);
            if amp.abs() < 1e-12 {
                continue;
            }

            let scale = match mode {
                SourceInjectionMode::Additive { scale } => scale,
                SourceInjectionMode::Boundary => 1.0,
            };

            if !dpx_zeroed {
                self.dpx.fill(0.0);
                dpx_zeroed = true;
            }
            add_masked_source_term(
                &mut self.dpx,
                mask,
                amp * scale * mass_source_scale * source_gain,
            );
            has_sources = true;
        }

        if !has_sources {
            return Ok(());
        }

        // Theorem (PSTD Split-Density Source Injection, Treeby & Cox 2010 Eq. 16–18):
        //
        // k-Wave injects into exactly n_active density components with per-component scale
        //   rho_scale = 2·Δt / (n_active · c₀ · Δx)
        // so that the total density change per step = n_active × rho_scale × s = 2Δt·s/(c₀·Δx).
        //
        // kwavers has 3 split-density arrays (ρₓ,ρᵧ,ρ_z) in the EOS p = c²·(ρₓ+ρᵧ+ρ_z).
        // Each inactive dimension (dim=1) receives no divergence update from the propagator,
        // so injecting into its density array causes monotonic accumulation that grows without
        // bound over all Nt steps — a static pressure bias scaling with Nt × source amplitude.
        //
        // Correctness invariant: inject ONLY into active-dimension density arrays (n_active of them),
        // with density_scale = 1.0 so that:
        //   total EOS contribution per step = n_active × dpx × 1.0
        //   dpx = signal × 2Δt / (n_active · c₀ · Δx)   (from source_handler scaling)
        //   → total = 2Δt·signal / (c₀·Δx)   ← matches k-Wave identically
        //
        // Special case — CylindricalAS: only ρₓ (axial) and ρ_z (radial) are updated by the
        // propagator; ρᵧ must NOT receive injection.
        let is_axisymmetric = self.config.geometry == SolverGeometry::CylindricalAS;

        // Active-dimension flags for the Cartesian non-axisymmetric path.
        let has_y = self.grid.ny > 1;
        let has_z = self.grid.nz > 1;

        match p_mode {
            kwavers_source::SourceMode::Dirichlet => {
                // Override split density components at source nodes pre-EOS:
                //   ρ_α[src] = p_dir(t) / (n_active · c₀²)
                // matching k-Wave's KSpaceFirstOrderSolver::addPressureSource()
                // executed prior to computePressure(). In lossless linear media
                // this equals a post-EOS pressure override; in absorbing media
                // the EOS loss/dispersion terms see the overridden density.
                let (ry, rz) = if is_axisymmetric {
                    (None, Some(&mut self.rhoz))
                } else {
                    (
                        has_y.then_some(&mut self.rhoy),
                        has_z.then_some(&mut self.rhoz),
                    )
                };
                self.source_handler.enforce_density_dirichlet(
                    shifted_time_index,
                    &mut self.rhox,
                    ry,
                    rz,
                );
            }
            kwavers_source::SourceMode::Additive => {
                // R2C: dpx (nx,ny,nz) → p_k (nx,ny,nz_c); source_kappa pre-truncated to nz_c.
                filter_real_field_in_place(
                    &self.fft,
                    &mut self.p_k,
                    &self.source_kappa,
                    &mut self.dpx,
                );

                if is_axisymmetric {
                    add_density_source_components(
                        &mut self.rhox,
                        None,
                        Some(&mut self.rhoz),
                        &self.dpx,
                    );
                } else {
                    match (has_y, has_z) {
                        (true, true) => {
                            add_density_source_components(
                                &mut self.rhox,
                                Some(&mut self.rhoy),
                                Some(&mut self.rhoz),
                                &self.dpx,
                            );
                        }
                        (true, false) => {
                            // Quasi-2D (NZ=1): ρ_z never receives z-divergence update;
                            // injecting here causes unbounded accumulation → must be skipped.
                            add_density_source_components(
                                &mut self.rhox,
                                Some(&mut self.rhoy),
                                None,
                                &self.dpx,
                            );
                        }
                        (false, true) => {
                            // XZ plane (NY=1): ρᵧ has no y-divergence update.
                            add_density_source_components(
                                &mut self.rhox,
                                None,
                                Some(&mut self.rhoz),
                                &self.dpx,
                            );
                        }
                        (false, false) => {
                            // 1D (NY=1, NZ=1): only ρₓ participates.
                            add_density_source_components(&mut self.rhox, None, None, &self.dpx);
                        }
                    }
                }
            }
            kwavers_source::SourceMode::AdditiveNoCorrection => {
                if is_axisymmetric {
                    add_density_source_components(
                        &mut self.rhox,
                        None,
                        Some(&mut self.rhoz),
                        &self.dpx,
                    );
                } else {
                    match (has_y, has_z) {
                        (true, true) => {
                            add_density_source_components(
                                &mut self.rhox,
                                Some(&mut self.rhoy),
                                Some(&mut self.rhoz),
                                &self.dpx,
                            );
                        }
                        (true, false) => {
                            // Quasi-2D (NZ=1): ρ_z must not receive injection.
                            add_density_source_components(
                                &mut self.rhox,
                                Some(&mut self.rhoy),
                                None,
                                &self.dpx,
                            );
                        }
                        (false, true) => {
                            // XZ plane (NY=1): ρᵧ must not receive injection.
                            add_density_source_components(
                                &mut self.rhox,
                                None,
                                Some(&mut self.rhoz),
                                &self.dpx,
                            );
                        }
                        (false, false) => {
                            // 1D (NY=1, NZ=1): only ρₓ participates.
                            add_density_source_components(&mut self.rhox, None, None, &self.dpx);
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Add the grid (`u_mask` + `u_signal`) velocity source after the velocity
    /// update.
    ///
    /// In `Additive` mode the scaled source field of each component is passed
    /// through the k-space source correction as a spectral filter before it is
    /// added, exactly as k-Wave does (`kspaceFirstOrder3D`, additive `u_mode`):
    ///
    /// ```text
    ///   source_mat(u_source_pos_index) = source.ux(:, t_index)
    ///   ux_sgx = ux_sgx + real(ifftn(source_kappa .* fftn(source_mat)))
    /// ```
    ///
    /// `source_kappa = ifftshift(cos(c_ref·|k|·Δt/2))` is a k-space array; the
    /// `ifftshift` only puts it into FFT order. Reading it as a per-voxel weight
    /// gave each source point a gain set by its grid position (#1565), so a
    /// translated source produced a different field. This is the same filter
    /// the pressure source already receives in [`Self::apply_pressure_sources`].
    /// `Dirichlet` and `AdditiveNoCorrection` write the source values directly.
    ///
    /// # Errors
    /// Returns an error if an active procedural tone has a nonfinite phase.
    pub(super) fn apply_velocity_sources(
        &mut self,
        time_index: usize,
        dt: f64,
    ) -> KwaversResult<()> {
        if self.source_handler.velocity_mode() != kwavers_source::SourceMode::Additive {
            return self.source_handler.inject_force_source(
                time_index,
                dt,
                &mut self.fields.ux,
                &mut self.fields.uy,
                &mut self.fields.uz,
            );
        }
        // dpx, dpy and div_u are free between the velocity update and the
        // density update, which overwrites div_u before reading it.
        self.dpx.fill(0.0);
        self.dpy.fill(0.0);
        self.div_u.fill(0.0);
        self.source_handler.inject_force_source(
            time_index,
            dt,
            &mut self.dpx,
            &mut self.dpy,
            &mut self.div_u,
        )?;
        for (source, velocity) in [
            (&mut self.dpx, &mut self.fields.ux),
            (&mut self.dpy, &mut self.fields.uy),
            (&mut self.div_u, &mut self.fields.uz),
        ] {
            if source.iter().all(|&value| value == 0.0) {
                continue;
            }
            filter_real_field_in_place(&self.fft, &mut self.p_k, &self.source_kappa, source);
            // With no second or third target this is the plain field add.
            add_density_source_components(velocity, None, None, source);
        }
        Ok(())
    }

    /// Apply dynamic velocity sources registered via the `Arc<dyn Source>`
    /// API (e.g. elastic mode-isolation tests).
    ///
    /// **Note on scaling.** The k-Wave additive scaling
    /// `2·c₀·Δt/Δα` for velocity sources is applied in the
    /// [`SourceHandler::inject_force_source`] path (used by
    /// `Source.from_velocity_mask` / k-Wave-style `u_mask + u_signal`).
    /// The dynamic-source path here is reserved for the elastic
    /// mode-isolation API where the user-supplied amplitude IS the velocity
    /// to be injected (matching the `DIR-DIR` peak-ratio = 0.99 fixture in
    /// the elastic 2×2 parity study); applying the scaling here would
    /// regress that contract. If a future caller needs k-Wave-style scaling
    /// on the dynamic-source path, bridge it via the `SourceHandler` API
    /// instead.
    pub(crate) fn apply_dynamic_velocity_sources(&mut self, dt: f64) {
        let t = self.time_step_index as f64 * dt;
        for (source, mask) in &self.dynamic_sources {
            // Dispatch on the source type before sampling: `amplitude` may
            // be stateful, and pressure sources are sampled (at the shifted
            // time) in `apply_pressure_sources` — evaluating it here as well
            // called it twice per step for pressure sources (#1243).
            let field = match source.source_type() {
                SourceField::VelocityX => &mut self.fields.ux,
                SourceField::VelocityY => &mut self.fields.uy,
                SourceField::VelocityZ => &mut self.fields.uz,
                SourceField::Pressure => continue,
            };
            let amp = source.amplitude(t);
            if amp.abs() < 1e-12 {
                continue;
            }
            add_masked_source_term(field, mask, amp);
        }
    }
}
