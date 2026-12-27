//! Time-step recording for SensorRecorder.

use kwavers_core::error::KwaversResult;

use super::SensorRecorder;

#[doc(hidden)]
pub trait PressureSamples3 {
    fn value_at(&self, i: usize, j: usize, k: usize) -> f64;
}

impl PressureSamples3 for leto::Array3<f64> {
    fn value_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self[[i, j, k]]
    }
}

impl SensorRecorder {
    /// Set the k-Wave 1-based `sensor.record_start_index` for statistics
    /// and time-averaged intensity accumulation (`p_max`, `p_min`, `p_rms`,
    /// `p_final`, velocity stats, and `I_avg_x`/`I_avg_y`/`I_avg_z`).
    ///
    /// Both `0` and `1` start accumulating at the first recorded step (skip 0).
    /// Time-series buffers continue to record every step so callers that trim
    /// leading columns (e.g. `trim_initial_recorder_view`) keep identical indexing.
    pub fn set_record_start_index(&mut self, record_start_index: usize) {
        self.record_start_skip = record_start_index.saturating_sub(1);
    }

    /// Start a new recording with the same sensor selection and capacity.
    ///
    /// Clears samples and statistics in place. Existing buffers are retained,
    /// including storage visible through full-capacity and checkpoint views.
    pub fn reset(&mut self) {
        self.next_step = 0;
        self.pending_velocity_step = None;
        for buffer in [
            &mut self.pressure,
            &mut self.ux_data,
            &mut self.uy_data,
            &mut self.uz_data,
            &mut self.ix_data,
            &mut self.iy_data,
            &mut self.iz_data,
        ]
        .into_iter()
        .chain(&mut self.collocated)
        .flatten()
        {
            buffer.fill(0.0);
        }
        for sum in [&mut self.ix_sum, &mut self.iy_sum, &mut self.iz_sum]
            .into_iter()
            .flatten()
        {
            sum.fill(0.0);
        }
        if let Some(stats) = &mut self.stats {
            stats.reset();
        }
        for stats in [&mut self.ux_stats, &mut self.uy_stats, &mut self.uz_stats]
            .into_iter()
            .flatten()
        {
            stats.reset();
        }
    }

    /// Record one pressure time step at all sensor positions.
    ///
    /// Also updates pressure spatial statistics (max/min/rms/final) when
    /// the recorder was created with [`with_modes`](Self::with_modes) or
    /// [`with_spec`](Self::with_spec) and the relevant modes were requested.
    ///
    /// Silently returns `Ok(())` after `expected_steps` have been recorded
    /// (matching k-Wave's behaviour of stopping after the sensor buffer is full).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn record_step<P>(&mut self, pressure_field: &P) -> KwaversResult<()>
    where
        P: PressureSamples3 + crate::recorder::pressure_statistics::PressureArray3Access,
    {
        if self.next_step >= self.expected_steps {
            return Ok(());
        }

        // Capture the column before pressure advances the cursor.
        self.pending_velocity_step = self.needs_velocity().then_some(self.next_step);
        if self.next_step >= self.record_start_skip {
            if let Some(ref mut stats) = self.stats {
                stats.update(pressure_field);
            }
        }

        if self.sensor_indices.is_empty() {
            self.next_step = self.next_step.saturating_add(1);
            return Ok(());
        }

        if let Some(ref mut pressure) = self.pressure {
            for (row, &(i, j, k)) in self.sensor_indices.iter().enumerate() {
                pressure[[row, self.next_step]] = pressure_field.value_at(i, j, k);
            }
        }

        self.next_step += 1;
        Ok(())
    }

    /// Record one pressure time step using pre-filtered per-sensor values.
    ///
    /// Full-grid pressure statistics (when enabled) are still updated from
    /// `pressure_field`, while the per-sensor time series stores `values[row]`.
    ///
    /// # Errors
    /// - Returns [`Err`] if `values.len()` does not match the number of
    ///   registered sensors.
    pub fn record_step_values<P>(&mut self, pressure_field: &P, values: &[f64]) -> KwaversResult<()>
    where
        P: PressureSamples3 + crate::recorder::pressure_statistics::PressureArray3Access,
    {
        if values.len() != self.sensor_indices.len() {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "Expected {} pre-filtered sensor values, got {}",
                self.sensor_indices.len(),
                values.len()
            )));
        }

        if self.next_step >= self.expected_steps {
            return Ok(());
        }

        // Capture the column before pressure advances the cursor.
        self.pending_velocity_step = self.needs_velocity().then_some(self.next_step);
        if self.next_step >= self.record_start_skip {
            if let Some(ref mut stats) = self.stats {
                stats.update(pressure_field);
            }
        }

        if self.sensor_indices.is_empty() {
            self.next_step = self.next_step.saturating_add(1);
            return Ok(());
        }

        if let Some(ref mut pressure) = self.pressure {
            for (row, &val) in values.iter().enumerate() {
                pressure[[row, self.next_step]] = val;
            }
        }

        self.next_step += 1;
        Ok(())
    }
}
