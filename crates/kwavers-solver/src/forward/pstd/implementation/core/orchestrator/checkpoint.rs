use super::PSTDSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;
use leto::Array3 as LetoArray3;

fn clone_field(input: &LetoArray3<f64>) -> leto::Array3<f64> {
    input.to_contiguous()
}

fn assign_field(dst: &mut LetoArray3<f64>, src: &leto::Array3<f64>) {
    assert_eq!(
        dst.shape(),
        [src.shape()[0], src.shape()[1], src.shape()[2]],
        "checkpoint restore shape mismatch"
    );
    for (dst_value, src_value) in dst.iter_mut().zip(src.iter()) {
        *dst_value = *src_value;
    }
}

impl PSTDSolver {
    /// Run `checkpoint_steps` steps then persist full solver state to `path`.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn run_to_checkpoint(
        &mut self,
        checkpoint_steps: usize,
        path: &std::path::Path,
    ) -> KwaversResult<()> {
        use crate::forward::pstd::checkpoint::PSTDCheckpoint;

        // Mirror run_orchestrated convention: only record initial state for IVP (p0) sources.
        self.record_initial_ivp()?;
        for _ in 0..checkpoint_steps {
            self.step_forward()?;
        }

        let (sensor_data, sensor_next_step, sensor_expected_steps) = self
            .sensor_recorder
            .checkpoint_state_view()
            .map_or_else(
                || {
                    (
                        None,
                        self.sensor_recorder.recorded_sample_count(),
                        self.sensor_recorder.expected_steps(),
                    )
                },
                |(view, ns, es)| (Some(view.to_contiguous()), ns, es),
            );
        let sensor_record_start_skip = self.sensor_recorder.record_start_skip();
        let recorder_accumulators = self.sensor_recorder.checkpoint_accumulators();
        let recorder_time_series = self.sensor_recorder.checkpoint_time_series();

        // Zero-clone: serialize directly from borrowed solver field references.
        // Avoids 6 × Array3<f64>::clone() — for a 256³ grid this saves ~768 MiB
        // of intermediate allocations per checkpoint.
        let rhox = clone_field(&self.rhox);
        let rhoy = clone_field(&self.rhoy);
        let rhoz = clone_field(&self.rhoz);
        let sensor_data_nd = sensor_data.clone();
        let previous = self.kspace_operators.as_ref().and_then(|operators| {
            operators
                .previous_pressure()
                .map(|field| field.to_contiguous())
        });
        PSTDCheckpoint::save_borrowed(
            path,
            self.grid.nx,
            self.grid.ny,
            self.grid.nz,
            self.time_step_index,
            self.config.nt,
            self.config.dt,
            &self.fields.p,
            &self.fields.ux,
            &self.fields.uy,
            &self.fields.uz,
            &rhox,
            &rhoy,
            &rhoz,
            sensor_data_nd.as_ref(),
            sensor_next_step,
            sensor_expected_steps,
            sensor_record_start_skip,
            previous.as_ref(),
            recorder_accumulators.as_ref(),
            recorder_time_series.as_ref(),
        )
    }

    /// Restore state from `path` and run `remaining_steps` steps to completion.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn run_from_checkpoint(
        &mut self,
        path: &std::path::Path,
        remaining_steps: usize,
    ) -> KwaversResult<Option<Array2<f64>>> {
        use crate::forward::pstd::checkpoint::PSTDCheckpoint;

        let ckpt = PSTDCheckpoint::load(path)?;
        self.run_from_checkpoint_loaded(ckpt, path, remaining_steps)
    }

    /// Restore state from an already loaded checkpoint and continue the run.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn run_from_checkpoint_loaded(
        &mut self,
        ckpt: crate::forward::pstd::checkpoint::PSTDCheckpoint,
        path: &std::path::Path,
        remaining_steps: usize,
    ) -> KwaversResult<Option<Array2<f64>>> {
        ckpt.validate_restore_contract(
            self.grid.nx,
            self.grid.ny,
            self.grid.nz,
            self.config.nt,
            self.config.dt,
        )?;

        let expected_remaining = self
            .config
            .nt
            .checked_sub(ckpt.time_step_index)
            .ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "checkpoint time_step_index {} exceeds solver total_steps {}",
                    ckpt.time_step_index, self.config.nt
                ))
            })?;
        if remaining_steps != expected_remaining {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint remaining_steps {} ≠ expected {}",
                remaining_steps, expected_remaining
            )));
        }
        if ckpt.previous.is_some() && self.kspace_operators.is_none() {
            return Err(KwaversError::InvalidInput(
                "checkpoint second-order pressure requires KSpaceSecondOrder".to_owned(),
            ));
        }

        self.fields.p.assign(&ckpt.p);
        self.fields.ux.assign(&ckpt.ux);
        self.fields.uy.assign(&ckpt.uy);
        self.fields.uz.assign(&ckpt.uz);
        assign_field(&mut self.rhox, &ckpt.rhox);
        assign_field(&mut self.rhoy, &ckpt.rhoy);
        assign_field(&mut self.rhoz, &ckpt.rhoz);
        self.time_step_index = ckpt.time_step_index;
        if let Some(previous) = ckpt.previous {
            let operators = self.kspace_operators.as_mut().ok_or_else(|| {
                KwaversError::InvalidInput(
                    "checkpoint second-order pressure requires KSpaceSecondOrder".to_owned(),
                )
            })?;
            operators.install_previous_pressure(self.c_ref, self.config.dt, previous)?;
        }

        let has_sensor_cursor = ckpt.sensor_data.is_some()
            || ckpt.sensor_expected_steps != 0
            || ckpt.sensor_next_step != 0;
        if has_sensor_cursor
            && ckpt.sensor_expected_steps != self.sensor_recorder.expected_steps()
        {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint sensor_expected_steps {} ≠ recorder expected_steps {}",
                ckpt.sensor_expected_steps,
                self.sensor_recorder.expected_steps()
            )));
        }

        self.sensor_recorder
            .set_record_start_skip(ckpt.sensor_record_start_skip);
        if let Some(sensor_data) = ckpt.sensor_data {
            self.sensor_recorder
                .restore_from_checkpoint(sensor_data, ckpt.sensor_next_step)?;
        } else if has_sensor_cursor {
            self.sensor_recorder
                .restore_next_step(ckpt.sensor_next_step)?;
        }
        if let Some(accumulators) = ckpt.recorder_accumulators.as_ref() {
            self.sensor_recorder.restore_accumulators(accumulators)?;
        }
        if let Some(time_series) = ckpt.recorder_time_series.as_ref() {
            self.sensor_recorder
                .restore_time_series(time_series, ckpt.sensor_next_step)?;
        } else if ckpt.time_series_section_present {
            // A Wave 6+ checkpoint explicitly recorded no velocity/intensity time series;
            // still invoke restore_time_series so resuming into a recorder with those
            // buffers allocated is strictly rejected instead of silently zero-filling.
            let empty =
                kwavers_receiver::recorder::simple::RecorderTimeSeriesCheckpoint::default();
            self.sensor_recorder
                .restore_time_series(&empty, ckpt.sensor_next_step)?;
        }

        let _ = std::fs::remove_file(path);

        for _ in 0..remaining_steps {
            self.step_forward()?;
        }
        Ok(self.sensor_recorder.extract_pressure_data())
    }
}
