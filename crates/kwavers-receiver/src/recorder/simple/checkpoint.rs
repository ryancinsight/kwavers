/// Checkpoint save/restore for [`SensorRecorder`].
///
/// # Theorem (checkpoint invariant)
///
/// Let `R` be a `SensorRecorder` that has recorded `k` steps into a buffer of
/// capacity `N` (so `R.next_step = k`, `R.expected_steps = N`).  Define the
/// checkpoint triple `(D, k, N)` where `D = R.pressure[.., ..k]`.
///
/// **Restoration contract**: given a fresh `SensorRecorder R'` with
/// `R'.expected_steps = N` and the same sensor index set, calling
/// `R'.restore_from_checkpoint(D, k)` establishes:
///   1. `R'.next_step = k`
///   2. `R'.pressure[.., ..k] = D`  (column-wise equality)
///   3. `R'.pressure[.., k..N]` remains initialised to zero (ready for the
///      remaining `N - k` recording steps).
///
/// These three invariants together guarantee bit-exact continuation: any step
/// appended after restoration writes to column `k` (and beyond) in both the
/// original and the restored recorder.
use crate::recorder::pressure_statistics::PressureFieldStatistics;
use crate::recorder::velocity_statistics::VelocityComponentStats;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, Array2, ArrayView2};

use super::SensorRecorder;

/// Snapshot of running statistics and intensity-sum accumulators for checkpointing.
///
/// Each field is `Some` when the corresponding accumulator was allocated on the
/// checkpointed recorder.
#[derive(Debug, Clone, Default)]
pub struct RecorderAccumulatorsCheckpoint {
    pub pressure_stats: Option<PressureFieldStatistics>,
    pub ux_stats: Option<VelocityComponentStats>,
    pub uy_stats: Option<VelocityComponentStats>,
    pub uz_stats: Option<VelocityComponentStats>,
    pub ix_sum: Option<Array1<f64>>,
    pub iy_sum: Option<Array1<f64>>,
    pub iz_sum: Option<Array1<f64>>,
}

impl RecorderAccumulatorsCheckpoint {
    /// Returns `true` if no accumulators are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pressure_stats.is_none()
            && self.ux_stats.is_none()
            && self.uy_stats.is_none()
            && self.uz_stats.is_none()
            && self.ix_sum.is_none()
            && self.iy_sum.is_none()
            && self.iz_sum.is_none()
    }
}

/// Snapshot of optional velocity and intensity time-series buffers for checkpointing.
///
/// Each field is `Some` when the corresponding buffer was allocated on the
/// checkpointed recorder, containing columns `0..next_step` (shape `(n_sensors, next_step)`).
#[derive(Debug, Clone, Default)]
pub struct RecorderTimeSeriesCheckpoint {
    pub ux_data: Option<Array2<f64>>,
    pub uy_data: Option<Array2<f64>>,
    pub uz_data: Option<Array2<f64>>,
    pub ix_data: Option<Array2<f64>>,
    pub iy_data: Option<Array2<f64>>,
    pub iz_data: Option<Array2<f64>>,
}

impl RecorderTimeSeriesCheckpoint {
    /// Returns `true` if no velocity or intensity time-series buffers are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ux_data.is_none()
            && self.uy_data.is_none()
            && self.uz_data.is_none()
            && self.ix_data.is_none()
            && self.iy_data.is_none()
            && self.iz_data.is_none()
    }
}

fn slice_recorded_prefix(buffer: Option<&Array2<f64>>, next_step: usize) -> Option<Array2<f64>> {
    let data = buffer?;
    let rows = data.shape()[0];
    data.slice(&[(0, rows, 1), (0, next_step, 1)])
        .ok()
        .map(|view| view.to_contiguous())
}

impl SensorRecorder {
    // ── Checkpoint ───────────────────────────────────────────────────────────

    /// Return the configured recorder capacity (`expected_steps`).
    #[must_use]
    pub fn expected_steps(&self) -> usize {
        self.expected_steps
    }

    /// Borrow partial sensor data accumulated so far, for checkpointing.
    ///
    /// Returns `(view, next_step, expected_steps)` where `view` has shape
    /// `(n_sensors, next_step)`. This is the zero-copy checkpoint source of
    /// truth; owned checkpoint creation composes this method with `to_owned()`.
    #[must_use]
    pub fn checkpoint_state_view(&self) -> Option<(ArrayView2<'_, f64>, usize, usize)> {
        Some((
            self.recorded_pressure_view()?,
            self.next_step,
            self.expected_steps,
        ))
    }

    /// Return partial sensor data accumulated so far, for checkpointing.
    ///
    /// Returns `(data, next_step, expected_steps)` where `data` has shape
    /// `(n_sensors, next_step)`. Returns `None` when no sensor mask is active.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    #[must_use]
    pub fn checkpoint_state(&self) -> Option<(Array2<f64>, usize, usize)> {
        self.checkpoint_state_view()
            .map(|(view, next_step, expected_steps)| {
                (view.to_contiguous(), next_step, expected_steps)
            })
    }

    /// Return the number of leading time steps skipped before statistics accumulation.
    ///
    /// Derived from k-Wave's 1-based `sensor.record_start_index` (`0` and `1` both map to `0`).
    /// Checkpoint writers persist this alongside [`checkpoint_state_view`](Self::checkpoint_state_view)
    /// without breaking the existing 3-tuple return type.
    #[must_use]
    pub fn record_start_skip(&self) -> usize {
        self.record_start_skip
    }

    /// Restore the leading statistics-skip count captured in a checkpoint.
    pub fn set_record_start_skip(&mut self, skip: usize) {
        self.record_start_skip = skip;
    }

    /// Snapshot running pressure/velocity statistics and intensity-sum accumulators.
    ///
    /// Returns `None` when none of those accumulators are allocated on this recorder.
    #[must_use]
    pub fn checkpoint_accumulators(&self) -> Option<RecorderAccumulatorsCheckpoint> {
        let acc = RecorderAccumulatorsCheckpoint {
            pressure_stats: self.stats.clone(),
            ux_stats: self.ux_stats.clone(),
            uy_stats: self.uy_stats.clone(),
            uz_stats: self.uz_stats.clone(),
            ix_sum: self.ix_sum.clone(),
            iy_sum: self.iy_sum.clone(),
            iz_sum: self.iz_sum.clone(),
        };
        (!acc.is_empty()).then_some(acc)
    }

    /// Restore running statistics and intensity-sum accumulators from a checkpoint.
    ///
    /// Returns an error if the set of allocated accumulators differs from the
    /// checkpoint or if any accumulator shape is incompatible.
    ///
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if an accumulator is present in
    ///   only one of the checkpoint or recorder.
    /// - Returns [`KwaversError::DimensionMismatch`] if any serialized accumulator
    ///   shape does not match the recorder's allocated accumulator shape.
    pub fn restore_accumulators(
        &mut self,
        acc: &RecorderAccumulatorsCheckpoint,
    ) -> KwaversResult<()> {
        match (self.stats.as_mut(), acc.pressure_stats.as_ref()) {
            (Some(dst), Some(src)) => {
                if dst.shape() != src.shape() {
                    return Err(KwaversError::DimensionMismatch(format!(
                        "checkpoint pressure stats shape {:?} ≠ recorder shape {:?}",
                        src.shape(),
                        dst.shape()
                    )));
                }
                *dst = src.clone();
            }
            (None, None) => {}
            (dst, src) => {
                return Err(KwaversError::InvalidInput(format!(
                    "checkpoint pressure_stats presence ({}) ≠ recorder pressure_stats presence ({})",
                    src.is_some(),
                    dst.is_some()
                )));
            }
        }
        for (label, dst_opt, src_opt) in [
            ("ux_stats", &mut self.ux_stats, &acc.ux_stats),
            ("uy_stats", &mut self.uy_stats, &acc.uy_stats),
            ("uz_stats", &mut self.uz_stats, &acc.uz_stats),
        ] {
            match (dst_opt.as_mut(), src_opt.as_ref()) {
                (Some(dst), Some(src)) => {
                    if dst.shape() != src.shape() {
                        return Err(KwaversError::DimensionMismatch(format!(
                            "checkpoint {label} shape {:?} ≠ recorder shape {:?}",
                            src.shape(),
                            dst.shape()
                        )));
                    }
                    *dst = src.clone();
                }
                (None, None) => {}
                (dst, src) => {
                    return Err(KwaversError::InvalidInput(format!(
                        "checkpoint {label} presence ({}) ≠ recorder {label} presence ({})",
                        src.is_some(),
                        dst.is_some()
                    )));
                }
            }
        }
        for (label, dst_opt, src_opt) in [
            ("ix_sum", &mut self.ix_sum, &acc.ix_sum),
            ("iy_sum", &mut self.iy_sum, &acc.iy_sum),
            ("iz_sum", &mut self.iz_sum, &acc.iz_sum),
        ] {
            match (dst_opt.as_mut(), src_opt.as_ref()) {
                (Some(dst), Some(src)) => {
                    if dst.len() != src.len() {
                        return Err(KwaversError::DimensionMismatch(format!(
                            "checkpoint {label} len {} ≠ recorder len {}",
                            src.len(),
                            dst.len()
                        )));
                    }
                    dst.assign(&src.view());
                }
                (None, None) => {}
                (dst, src) => {
                    return Err(KwaversError::InvalidInput(format!(
                        "checkpoint {label} presence ({}) ≠ recorder {label} presence ({})",
                        src.is_some(),
                        dst.is_some()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Snapshot optional velocity and intensity time-series prefixes (`0..next_step`).
    ///
    /// Returns `None` when none of those time-series buffers are allocated on this recorder.
    #[must_use]
    pub fn checkpoint_time_series(&self) -> Option<RecorderTimeSeriesCheckpoint> {
        let ts = RecorderTimeSeriesCheckpoint {
            ux_data: slice_recorded_prefix(self.ux_data.as_ref(), self.next_step),
            uy_data: slice_recorded_prefix(self.uy_data.as_ref(), self.next_step),
            uz_data: slice_recorded_prefix(self.uz_data.as_ref(), self.next_step),
            ix_data: slice_recorded_prefix(self.ix_data.as_ref(), self.next_step),
            iy_data: slice_recorded_prefix(self.iy_data.as_ref(), self.next_step),
            iz_data: slice_recorded_prefix(self.iz_data.as_ref(), self.next_step),
        };
        (!ts.is_empty()).then_some(ts)
    }

    /// Restore optional velocity and intensity time-series prefixes from a checkpoint.
    ///
    /// Returns an error if the set of allocated buffers differs from the
    /// checkpoint, if sensor counts differ, or if column counts do not match
    /// `next_step` (or exceed the recorder capacity).
    ///
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if a buffer is present in only
    ///   one of the checkpoint or recorder, if `next_step > expected_steps`, or
    ///   if a serialized column count does not equal `next_step`.
    /// - Returns [`KwaversError::DimensionMismatch`] if a serialized sensor
    ///   count does not match the recorder's sensor count.
    pub fn restore_time_series(
        &mut self,
        ts: &RecorderTimeSeriesCheckpoint,
        next_step: usize,
    ) -> KwaversResult<()> {
        for (label, dst_opt, src_opt) in [
            ("ux_data", &mut self.ux_data, &ts.ux_data),
            ("uy_data", &mut self.uy_data, &ts.uy_data),
            ("uz_data", &mut self.uz_data, &ts.uz_data),
            ("ix_data", &mut self.ix_data, &ts.ix_data),
            ("iy_data", &mut self.iy_data, &ts.iy_data),
            ("iz_data", &mut self.iz_data, &ts.iz_data),
        ] {
            match (dst_opt.as_mut(), src_opt.as_ref()) {
                (Some(dst), Some(src)) => {
                    let [dst_sensors, dst_cap] = dst.shape();
                    let [src_sensors, src_cols] = src.shape();
                    if src_sensors != dst_sensors {
                        return Err(KwaversError::DimensionMismatch(format!(
                            "checkpoint {label} sensor count {src_sensors} ≠ recorder sensor count {dst_sensors}"
                        )));
                    }
                    if next_step > dst_cap {
                        return Err(KwaversError::InvalidInput(format!(
                            "checkpoint {label} next_step {next_step} exceeds recorder capacity {dst_cap}"
                        )));
                    }
                    if src_cols != next_step {
                        return Err(KwaversError::InvalidInput(format!(
                            "checkpoint {label} has {src_cols} columns but next_step={next_step}"
                        )));
                    }
                    dst.slice_mut(&[(0, dst_sensors, 1), (0, next_step, 1)])
                        .map_err(|e| {
                            KwaversError::InternalError(format!(
                                "checkpoint {label} slice failed: {e}"
                            ))
                        })?
                        .assign(&src.view());
                }
                (None, None) => {}
                (dst, src) => {
                    return Err(KwaversError::InvalidInput(format!(
                        "checkpoint {label} presence ({}) ≠ recorder {label} presence ({})",
                        src.is_some(),
                        dst.is_some()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Restore the recording step cursor (`next_step`) independently of pressure data.
    ///
    /// Used when resuming stats-only, velocity-only, or intensity-only recorders
    /// that do not allocate a pressure time-series buffer.
    ///
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if `next_step` exceeds `expected_steps`.
    pub fn restore_next_step(&mut self, next_step: usize) -> KwaversResult<()> {
        if next_step > self.expected_steps {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint next_step {next_step} exceeds expected_steps {}",
                self.expected_steps
            )));
        }
        self.next_step = next_step;
        self.pending_velocity_step = None;
        Ok(())
    }

    /// Restore recorder state from a checkpoint.
    ///
    /// `data` must have shape `(n_sensors, next_step)`.
    /// # Errors
    /// - Returns [`KwaversError::DimensionMismatch`] if the precondition for mismatched array or grid dimensions is violated.
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn restore_from_checkpoint(
        &mut self,
        data: Array2<f64>,
        next_step: usize,
    ) -> KwaversResult<()> {
        let [n_sensors, n_recorded] = data.shape();
        if n_sensors != self.sensor_indices.len() {
            return Err(KwaversError::DimensionMismatch(format!(
                "checkpoint sensor count {n_sensors} ≠ recorder sensor count {}",
                self.sensor_indices.len()
            )));
        }
        if next_step > self.expected_steps {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint next_step {next_step} exceeds expected_steps {}",
                self.expected_steps
            )));
        }
        if n_recorded != next_step {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint data has {n_recorded} columns but next_step={next_step}"
            )));
        }
        let pressure = self
            .pressure
            .get_or_insert_with(|| Array2::zeros([n_sensors, self.expected_steps]));
        pressure
            .slice_mut(&[(0, n_sensors, 1), (0, next_step, 1)])
            .map_err(|e| KwaversError::InternalError(format!("checkpoint slice failed: {e}")))?
            .assign(&data.view());
        self.next_step = next_step;
        self.pending_velocity_step = None;
        Ok(())
    }
}
