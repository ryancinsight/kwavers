//! PSTD time-stepping kernel: `step_forward` and k-space variant.

use super::super::orchestrator::PSTDSolver;
use crate::forward::pstd::config::KSpaceMethod;
use crate::forward::pstd::implementation::k_space::PSTDKSOperators;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Fft3dInOutExt;
use leto::Array3;
use tracing::{enabled, trace, Level};

impl PSTDSolver {
    /// Perform a single time step using k-space pseudospectral method
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    #[inline]
    pub fn step_forward(&mut self) -> KwaversResult<()> {
        let dt = self.config.dt;
        let time_index = self.time_step_index;
        self.source_handler.validate_tone_step(dt, time_index)?;

        // Select the scalar second-order recurrence or coupled first-order path.
        if self.config.kspace_method == KSpaceMethod::KSpaceSecondOrder {
            if self.temporal_sources.iter().any(Option::is_some) {
                return Err(KwaversError::FeatureNotAvailable(
                    "Second-order pressure propagation cannot represent delayed channels"
                        .to_owned(),
                ));
            }
            return self.step_forward_second_order(dt);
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
            self.apply_velocity_sources(time_index, dt)?;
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

    /// Advance the second-order scalar pressure recurrence.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn step_forward_second_order(&mut self, dt: f64) -> KwaversResult<()> {
        if self.residual_gas_absorption.is_some() || self.sensor_recorder.needs_velocity() {
            return Err(KwaversError::FeatureNotAvailable(
                "KSpaceSecondOrder supports pressure recording only and no residual-gas absorption"
                    .to_owned(),
            ));
        }
        let mut ops = self.kspace_operators.take().ok_or_else(|| {
            KwaversError::InternalError(
                "Second-order spectral operators not initialized".to_owned(),
            )
        })?;
        let result = self.propagate_second_order(dt, &mut ops);
        self.kspace_operators = Some(ops);
        result?;
        self.sensor_recorder.record_step(&self.fields.p)?;
        self.time_step_index += 1;
        Ok(())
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
    /// Only the source-free pressure IVP is supported. Time-varying forcing
    /// is rejected at construction or registration rather than mis-scaled.
    ///
    /// **Homogeneity.** `c_ref = max(c0)` (the shared `kspace_reference_speed`) is used for every mode,
    /// so this propagator is exact only for homogeneous media. Heterogeneous media
    /// must use `KSpaceFirstOrder`, whose first-order split-field system carries `c(x)`
    /// in the equation of state.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn propagate_second_order(
        &mut self,
        dt: f64,
        kspace_ops: &mut PSTDKSOperators,
    ) -> KwaversResult<()> {
        let (fft, leapfrog) = kspace_ops.leapfrog(self.c_ref, dt)?;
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
        if let Some(previous) = leapfrog.previous.as_mut() {
            let old = previous
                .as_slice()
                .expect("invariant: the leapfrog previous pressure is an owned contiguous array");
            for (next, &old) in next.iter_mut().zip(old) {
                *next -= old;
            }
            // pⁿ becomes pⁿ⁻¹, pⁿ⁺¹ becomes the pressure, and the retired pⁿ⁻¹
            // buffer is the next step's pⁿ⁺¹.
            std::mem::swap(previous, &mut self.fields.p);
            std::mem::swap(&mut self.fields.p, &mut leapfrog.next);
        } else {
            // The first step has no pⁿ⁻¹ buffer to retire, so it builds one.
            let shape = leapfrog.next.shape();
            let advanced = std::mem::replace(&mut leapfrog.next, Array3::zeros(shape));
            leapfrog.previous = Some(std::mem::replace(&mut self.fields.p, advanced));
        }
        Ok(())
    }
}
