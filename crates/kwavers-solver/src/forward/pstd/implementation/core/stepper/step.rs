//! PSTD time-stepping kernel: `step_forward` and k-space variant.

use super::super::orchestrator::PSTDSolver;
use super::ops::add_gradient_source_term;
use crate::forward::pstd::config::KSpaceMethod;
use crate::forward::pstd::implementation::k_space::PSTDKSOperators;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Fft3dInOutExt;
use kwavers_source::SourceField;
use leto::Array3;
use tracing::{enabled, trace, warn, Level};

impl PSTDSolver {
    /// Perform a single time step using k-space pseudospectral method
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    #[inline]
    pub fn step_forward(&mut self) -> KwaversResult<()> {
        let dt = self.config.dt;
        let time_index = self.time_step_index;

        // FullKSpace → exact second-order k-space pressure propagator. StandardPSTD
        // and Hybrid both fall through to the split-field first-order kernel below
        // (Hybrid is not yet a true band-split; see KSpaceMethod::Hybrid docs).
        if self.config.kspace_method == KSpaceMethod::FullKSpace {
            return self.step_forward_kspace(dt, time_index);
        }

        // Time loop order matching C++ k-wave binary (KSpaceFirstOrderSolver.cpp):
        //   1. computePressureGradient + computeVelocity  (update_velocity)
        //   2. addVelocitySource
        //   3. computeVelocityGradient + computeDensity   (update_density)
        //   4. addPressureSource
        //   5. computePressure (including absorption)      (update_pressure)

        self.update_velocity(dt)?;

        self.apply_dynamic_velocity_sources(dt);
        if self.source_handler.has_velocity_source() {
            self.source_handler.inject_force_source(
                time_index,
                &mut self.fields.ux,
                &mut self.fields.uy,
                &mut self.fields.uz,
            );
        }

        self.update_density(dt)?;

        self.apply_pressure_sources(time_index, dt)?;

        self.update_pressure(dt)?;

        // Dirichlet sources: override p[sensor] = data[t] directly post-EOS,
        // mirroring KWave.jl's time_reversal_boundary_data which sets p after
        // the normal density→pressure update rather than pre-setting density.
        // Density evolves naturally at sensor locations; apply_pressure_sources
        // is a no-op for Dirichlet mode.
        if self.source_handler.pressure_mode() == kwavers_source::SourceMode::Dirichlet {
            self.source_handler
                .enforce_pressure_dirichlet(self.time_step_index, &mut self.fields.p);
        }

        if enabled!(Level::TRACE)
            && (self.time_step_index < 5 || self.time_step_index.is_multiple_of(10))
        {
            let max_p = self.fields.p.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
            trace!(
                time_step = self.time_step_index,
                max_p,
                "After update_pressure"
            );
        }

        if self.filter.is_some() {
            self.apply_anti_aliasing_filter()?;
        }

        // NOTE: PML is already applied inside update_velocity() and
        // update_density() to the split velocity/density fields,
        // matching K-Wave's convention. Pressure (p = c²·Σρ) is computed
        // from the already-damped density, so no additional boundary
        // application is needed here.

        self.sensor_recorder.record_step(&self.fields.p)?;
        if self.sensor_recorder.needs_velocity() {
            self.sensor_recorder.record_velocity_step(
                &self.fields.ux,
                &self.fields.uy,
                &self.fields.uz,
            )?;
        }

        self.time_step_index += 1;

        Ok(())
    }

    /// Time step using full k-space pseudospectral method (dispersion-free).
    ///
    /// # Timestep contract
    ///
    /// `config.dt` is fixed for the life of a run. Assigning a new value is
    /// allowed only at a restart: the clock is 0, pressure and velocity are
    /// zero, no `pⁿ⁻¹` is stored, and the mass-source history `p_eq` is zero.
    /// [`Self::restart_fullkspace`] is that state. A live change, while any of
    /// those is non-trivial, returns [`KwaversError::InvalidInput`] before
    /// pressure, velocity, `p_eq`, or the clock are modified. `time_index * dt`
    /// would not be the elapsed time after a step-size change, and dropping
    /// `pⁿ⁻¹` would discard the derivative of an active mode.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    /// - [`KwaversError::InvalidInput`] when `config.dt` changed during a live run.
    ///
    fn step_forward_kspace(&mut self, dt: f64, time_index: usize) -> KwaversResult<()> {
        if self.fullkspace_source_dt.to_bits() != dt.to_bits() {
            if !self.fullkspace_is_at_restart() {
                return Err(live_timestep_change());
            }
            self.rebuild_fullkspace_source_for_time_step(dt);
        }
        self.dpx.fill(0.0);
        self.inject_fullkspace_pressure_source(time_index, dt)?;

        let t = time_index as f64 * dt;
        for (idx, (source, _mask)) in self.dynamic_sources.iter().enumerate() {
            // The pressure pass already evaluated this callback. A second call
            // would change a stateful source.
            if source.source_type() == SourceField::Pressure {
                continue;
            }
            let amp = source.amplitude(t);
            if amp.abs() < 1e-12 {
                continue;
            }

            match source.source_type() {
                SourceField::Pressure => {}
                SourceField::VelocityX | SourceField::VelocityY | SourceField::VelocityZ => {
                    // Pressure-equivalent injection for velocity sources in the FullKSpace
                    // pressure-only scheme.
                    //
                    // From the linearised acoustic equations (eliminating velocity):
                    //   ∂²p/∂t² = c²∇²p − c²∇·f_u
                    // For a velocity source f_u = amp(t)·mask(x)·ê_α:
                    //   S_p = −c²·amp·∂mask/∂α
                    let c_sq = self.c_ref * self.c_ref;
                    match self.velocity_source_grad_masks.get(idx) {
                        Some(Some(grad_mask)) => {
                            add_gradient_source_term(&mut self.dpx, grad_mask, -c_sq * amp);
                        }
                        Some(None) => {}
                        None => {
                            warn!(
                                "velocity_source_grad_masks[{}] missing — source index \
                                 out of sync with dynamic_sources; source dropped",
                                idx
                            );
                        }
                    }
                }
            }
        }

        let mut ops = self.kspace_operators.take().ok_or_else(|| {
            KwaversError::Config(kwavers_core::error::ConfigError::InvalidValue {
                parameter: "kspace_operators".to_owned(),
                value: "None".to_owned(),
                constraint: "k-space operators must be initialized for FullKSpace method"
                    .to_owned(),
            })
        })?;

        let source_term = std::mem::replace(&mut self.dpx, Array3::zeros([0, 0, 0]));
        self.propagate_kspace(dt, &source_term, &mut ops)?;
        self.dpx = source_term;
        self.kspace_operators = Some(ops);

        self.apply_boundary(time_index)?;
        self.sensor_recorder.record_step(&self.fields.p)?;
        if self.sensor_recorder.needs_velocity() {
            self.sensor_recorder.record_velocity_step(
                &self.fields.ux,
                &self.fields.uy,
                &self.fields.uz,
            )?;
        }
        self.time_step_index += 1;

        Ok(())
    }

    /// Clear the FullKSpace wave, source history, and clock so a new `config.dt` is a restart.
    ///
    /// Zeros pressure and velocity, clears `p_eq` and `pⁿ⁻¹`, and sets the
    /// time index to 0. Does not change `config.dt`. The next
    /// [`Self::step_forward`] rebuilds `ρ_src` and `source_kappa` when that
    /// value differs from the one the weights were built with. Calling this
    /// in the middle of a run discards the wave; it is the explicit restart,
    /// not a way to continue an active mode under a new step.
    pub fn restart_fullkspace(&mut self) {
        self.fields.p.fill(0.0);
        self.fields.ux.fill(0.0);
        self.fields.uy.fill(0.0);
        self.fields.uz.fill(0.0);
        self.time_step_index = 0;
        if let Some(operators) = self.kspace_operators.as_mut() {
            operators.mass_source_pressure.fill(0.0);
            operators.restart_leapfrog();
        }
    }

    /// Install `pⁿ⁻¹` for a source-free mode that already has a derivative.
    #[cfg(test)]
    pub(crate) fn seed_fullkspace_previous_pressure(&mut self, previous: Array3<f64>) {
        let dt = self.config.dt;
        let c_ref = self.c_ref;
        if let Some(operators) = self.kspace_operators.as_mut() {
            operators.seed_previous_pressure(c_ref, dt, previous);
        }
    }

    /// True when a new `config.dt` would not discard an active wave or clock.
    fn fullkspace_is_at_restart(&self) -> bool {
        if self.time_step_index != 0 {
            return false;
        }
        let resting = |field: &Array3<f64>| field.iter().all(|value| *value == 0.0);
        if !resting(&self.fields.p)
            || !resting(&self.fields.ux)
            || !resting(&self.fields.uy)
            || !resting(&self.fields.uz)
        {
            return false;
        }
        self.kspace_operators.as_ref().is_none_or(|operators| {
            !operators.has_previous_pressure() && resting(&operators.mass_source_pressure)
        })
    }

    /// Advance the pressure field one step with the EXACT second-order
    /// dispersion-free k-space wave-equation propagator (homogeneous `c_ref`).
    ///
    /// ## Scheme
    ///
    /// For the lossless wave equation `∂²p/∂t² = c²∇²p`, every spectral mode is a
    /// harmonic oscillator `d²p̂/dt² = −(c|k|)² p̂` whose exact discrete recurrence is
    /// ```text
    /// p̂ⁿ⁺¹ = 2cos(c·|k|·Δt)·p̂ⁿ − p̂ⁿ⁻¹
    /// ```
    /// This is EXACT for any Δt (no CFL limit, no numerical dispersion) when `c` is
    /// constant — the defining property of the k-space method (Mast et al. 2001;
    /// Tabei, Mast & Waag 2002). The previous implementation applied a first-order
    /// forward Euler of `∂p/∂t = c²∇²p` (a diffusion equation, not the wave
    /// equation), which is the wrong PDE and unconditionally unstable.
    ///
    /// **First step (zero-velocity IVP).** With `∂p/∂t(0)=0` the solution is even in
    /// time, so `p̂⁻¹ = p̂¹` and the recurrence collapses to `p̂¹ = cos(c·|k|·Δt)·p̂⁰`
    /// (half the leapfrog coefficient). `kspace_ops.p_prev == None` selects this
    /// branch; thereafter the full `2cos` coefficient with explicit `pⁿ⁻¹`.
    ///
    /// **Sources.** `source_term` is the per-step pressure increment. For an
    /// additive mass source it is `N·c₀²·(ρ_srcⁿ − ρ_srcⁿ⁻¹)` after the optional
    /// `source_kappa` filter: the density increment StandardPSTD injects into
    /// each active component, converted by the equation of state and differenced
    /// because the wave equation is forced by `∂S_M/∂t`. Velocity sources are
    /// already a pressure-equivalent body force and are added as assembled.
    /// Source-free propagation is checked against the analytical 3-D Gaussian
    /// IVP in `pstd_fullkspace_gaussian_ivp_matches_analytical`; additive
    /// amplitude is checked in `fullkspace_source`.
    ///
    /// **Homogeneity.** `c_ref = medium.max_sound_speed()` is used for every mode,
    /// so this propagator is exact only for homogeneous media. Heterogeneous media
    /// must use `StandardPSTD`, whose first-order split-field system carries `c(x)`
    /// in the equation of state.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn propagate_kspace(
        &mut self,
        dt: f64,
        source_term: &Array3<f64>,
        kspace_ops: &mut PSTDKSOperators,
    ) -> KwaversResult<()> {
        let (fft, leapfrog) = kspace_ops.leapfrog(self.c_ref, dt);
        fft.forward_r2c_into(&self.fields.p, &mut leapfrog.spectrum);
        let factor = if leapfrog.previous.is_none() {
            0.5
        } else {
            1.0
        };
        let spectrum = leapfrog
            .spectrum
            .as_slice_mut()
            .expect("invariant: the leapfrog spectrum is an owned contiguous array");
        let coefficient = leapfrog
            .coefficient
            .as_slice()
            .expect("invariant: the leapfrog coefficient is an owned contiguous array");
        for (value, &coefficient) in spectrum.iter_mut().zip(coefficient) {
            *value *= factor * coefficient;
        }
        fft.inverse_c2r_into(&mut leapfrog.spectrum, &mut leapfrog.next);

        let next = leapfrog
            .next
            .as_slice_mut()
            .expect("invariant: the leapfrog next pressure is an owned contiguous array");
        let source = source_term.as_slice().expect(
            "invariant: the FullKSpace source term is the solver's owned contiguous buffer",
        );
        if let Some(previous) = leapfrog.previous.as_mut() {
            let old = previous
                .as_slice()
                .expect("invariant: the leapfrog previous pressure is an owned contiguous array");
            for ((next, &old), &source) in next.iter_mut().zip(old).zip(source) {
                *next += source - old;
            }
            // pⁿ becomes pⁿ⁻¹, pⁿ⁺¹ becomes the pressure, and the retired pⁿ⁻¹
            // buffer is the next step's pⁿ⁺¹.
            std::mem::swap(previous, &mut self.fields.p);
            std::mem::swap(&mut self.fields.p, &mut leapfrog.next);
        } else {
            for (next, &source) in next.iter_mut().zip(source) {
                *next += source;
            }
            // The first step has no pⁿ⁻¹ buffer to retire, so it builds one.
            let shape = leapfrog.next.shape();
            let advanced = std::mem::replace(&mut leapfrog.next, Array3::zeros(shape));
            leapfrog.previous = Some(std::mem::replace(&mut self.fields.p, advanced));
        }
        Ok(())
    }
}

fn live_timestep_change() -> KwaversError {
    KwaversError::InvalidInput(
        "FullKSpace rejects a live timestep change. Call restart_fullkspace() before assigning a new config.dt. A live change would discard p^{n-1}, which is the derivative of an active mode, and time_index*dt would no longer be the elapsed time.".to_owned(),
    )
}
