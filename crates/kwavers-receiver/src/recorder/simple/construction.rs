//! SensorRecorder constructor methods.
//!
//! Mask-based constructors order indices x-fastest (Fortran order) to match
//! k-Wave's `sensor.mask` convention. Explicit selections keep caller order.

use crate::recorder::config::RecordingMode;
use crate::recorder::fields::{SensorRecordField, SensorRecordSpec};
use crate::recorder::pressure_statistics::PressureFieldStatistics;
use crate::recorder::velocity_statistics::VelocityComponentStats;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use leto::{Array1, Array2, Array3 as LetoArray3};

use super::SensorRecorder;

#[doc(hidden)]
pub trait SensorMask3 {
    fn shape3(&self) -> [usize; 3];
    fn value_at(&self, i: usize, j: usize, k: usize) -> bool;
}

impl SensorMask3 for LetoArray3<bool> {
    fn shape3(&self) -> [usize; 3] {
        self.shape()
    }

    fn value_at(&self, i: usize, j: usize, k: usize) -> bool {
        self[[i, j, k]]
    }
}

impl SensorRecorder {
    /// Restore the pressure-only configuration of [`Self::new`], reusing
    /// trace storage when the mask and capacity still match.
    ///
    /// # Errors
    /// Invalid masks and unrepresentable trace dimensions leave all samples intact.
    pub fn reset_pressure_mask<M: SensorMask3>(
        &mut self,
        sensor_mask: Option<&M>,
        shape: (usize, usize, usize),
        expected_steps: usize,
    ) -> KwaversResult<()> {
        let indices = Self::build_sensor_indices(sensor_mask, shape)?;
        if self.expected_steps == expected_steps
            && self.sensor_indices == indices
            && self.stats.is_none()
            && self.record_spec.records_pressure()
            && self.record_spec.iter().count() == 1
        {
            self.reset();
        } else {
            *self = Self::from_ordered_indices(indices, expected_steps)?;
        }
        Ok(())
    }

    fn check_pressure_size(rows: usize, steps: usize) -> KwaversResult<()> {
        rows.checked_mul(steps)
            .and_then(|len| std::alloc::Layout::array::<f64>(len).ok())
            .ok_or_else(|| {
                KwaversError::InvalidInput("Sensor recording size overflow".to_owned())
            })?;
        Ok(())
    }

    /// Create a basic pressure-only recorder.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new<M>(
        sensor_mask: Option<&M>,
        shape: (usize, usize, usize),
        expected_steps: usize,
    ) -> KwaversResult<Self>
    where
        M: SensorMask3,
    {
        Self::with_modes(sensor_mask, shape, expected_steps, &[])
    }

    /// Create a recorder that also tracks pressure spatial statistics.
    ///
    /// Pass `modes` containing any of [`RecordingMode::MaxPressure`],
    /// [`RecordingMode::MinPressure`], [`RecordingMode::RmsPressure`],
    /// [`RecordingMode::FinalPressure`], or [`RecordingMode::AllStatistics`].
    /// An empty slice disables statistics (equivalent to `new`).
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn with_modes<M>(
        sensor_mask: Option<&M>,
        shape: (usize, usize, usize),
        expected_steps: usize,
        modes: &[RecordingMode],
    ) -> KwaversResult<Self>
    where
        M: SensorMask3,
    {
        let indices = Self::build_sensor_indices(sensor_mask, shape)?;
        Self::check_pressure_size(indices.len(), expected_steps)?;
        Ok(Self::pressure_with_modes(
            indices,
            shape,
            expected_steps,
            modes,
        ))
    }

    /// Record pressure at explicit grid indices, with optional spatial statistics.
    ///
    /// Each supplied index contributes one row in the original order. An empty
    /// selection still collects full-grid statistics when the mode requests them.
    ///
    /// # Errors
    ///
    /// Returns a validation error when an index lies outside the grid shape.
    pub fn with_ordered_modes(
        indices: &[(usize, usize, usize)],
        shape: (usize, usize, usize),
        expected_steps: usize,
        modes: &[RecordingMode],
    ) -> KwaversResult<Self> {
        if let Some(index) = indices
            .iter()
            .find(|&&(x, y, z)| x >= shape.0 || y >= shape.1 || z >= shape.2)
        {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: format!("Sensor index {index:?} is outside grid shape {shape:?}"),
                },
            ));
        }

        Self::check_pressure_size(indices.len(), expected_steps)?;
        Ok(Self::pressure_with_modes(
            indices.to_vec(),
            shape,
            expected_steps,
            modes,
        ))
    }

    fn pressure_with_modes(
        indices: Vec<(usize, usize, usize)>,
        shape: (usize, usize, usize),
        expected_steps: usize,
        modes: &[RecordingMode],
    ) -> Self {
        let needs_stats = modes.iter().any(|m| {
            matches!(
                m,
                RecordingMode::MaxPressure
                    | RecordingMode::MinPressure
                    | RecordingMode::RmsPressure
                    | RecordingMode::FinalPressure
                    | RecordingMode::AllStatistics
                    | RecordingMode::MaxMinPressure
                    | RecordingMode::MaxPressureAll
                    | RecordingMode::MinPressureAll
            )
        });

        let stats = needs_stats.then(|| PressureFieldStatistics::new(shape.0, shape.1, shape.2));
        Self::pressure_only(indices, expected_steps, stats)
    }

    fn pressure_only(
        sensor_indices: Vec<(usize, usize, usize)>,
        expected_steps: usize,
        stats: Option<PressureFieldStatistics>,
    ) -> Self {
        let pressure = (!sensor_indices.is_empty())
            .then(|| Array2::zeros([sensor_indices.len(), expected_steps]));
        Self {
            sensor_indices,
            pressure,
            expected_steps,
            next_step: 0,
            pending_velocity_step: None,
            stats,
            record_spec: SensorRecordSpec::pressure_only(),
            ux_data: None,
            uy_data: None,
            uz_data: None,
            collocated: [None, None, None],
            ix_data: None,
            iy_data: None,
            iz_data: None,
            ix_sum: None,
            iy_sum: None,
            iz_sum: None,
            ux_stats: None,
            uy_stats: None,
            uz_stats: None,
        }
    }

    /// Create a recorder driven by a [`SensorRecordSpec`] (full k-Wave parity).
    ///
    /// Allocates velocity time-series buffers and statistics accumulators
    /// according to `spec`.  This is the preferred entry point for any
    /// simulation that records velocity or intensity.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn with_spec<M>(
        sensor_mask: Option<&M>,
        shape: (usize, usize, usize),
        expected_steps: usize,
        spec: SensorRecordSpec,
    ) -> KwaversResult<Self>
    where
        M: SensorMask3,
    {
        let sensor_indices = Self::build_sensor_indices(sensor_mask, shape)?;
        let n = sensor_indices.len();

        let pressure = if spec.records_pressure() && n > 0 {
            Some(Array2::zeros([n, expected_steps]))
        } else {
            None
        };

        let stats = if spec.needs_pressure_stats() {
            Some(PressureFieldStatistics::new(shape.0, shape.1, shape.2))
        } else {
            None
        };

        let alloc_ts = |needs: bool| -> Option<Array2<f64>> {
            if needs && n > 0 {
                Some(Array2::zeros([n, expected_steps]))
            } else {
                None
            }
        };
        let alloc_vstats = |needs: bool| -> Option<VelocityComponentStats> {
            if needs {
                Some(VelocityComponentStats::new(shape.0, shape.1, shape.2))
            } else {
                None
            }
        };

        Ok(Self {
            sensor_indices,
            pressure,
            expected_steps,
            next_step: 0,
            pending_velocity_step: None,
            stats,
            ux_data: alloc_ts(spec.contains(SensorRecordField::VelocityX)),
            uy_data: alloc_ts(spec.contains(SensorRecordField::VelocityY)),
            uz_data: alloc_ts(spec.contains(SensorRecordField::VelocityZ)),
            collocated: [
                SensorRecordField::VelocityNonStaggeredX,
                SensorRecordField::VelocityNonStaggeredY,
                SensorRecordField::VelocityNonStaggeredZ,
            ]
            .map(|field| alloc_ts(spec.contains(field))),
            ix_data: alloc_ts(spec.contains(SensorRecordField::IntensityX)),
            iy_data: alloc_ts(spec.contains(SensorRecordField::IntensityY)),
            iz_data: alloc_ts(spec.contains(SensorRecordField::IntensityZ)),
            ix_sum: if spec.records_intensity_x() {
                Some(Array1::zeros([n]))
            } else {
                None
            },
            iy_sum: if spec.records_intensity_y() {
                Some(Array1::zeros([n]))
            } else {
                None
            },
            iz_sum: if spec.records_intensity_z() {
                Some(Array1::zeros([n]))
            } else {
                None
            },
            ux_stats: alloc_vstats(spec.needs_ux_stats()),
            uy_stats: alloc_vstats(spec.needs_uy_stats()),
            uz_stats: alloc_vstats(spec.needs_uz_stats()),
            record_spec: spec,
        })
    }

    /// Create a `SensorRecorder` from a pre-ordered list of grid indices.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn from_ordered_indices(
        indices: Vec<(usize, usize, usize)>,
        expected_steps: usize,
    ) -> KwaversResult<Self> {
        Self::check_pressure_size(indices.len(), expected_steps)?;
        Ok(Self::pressure_only(indices, expected_steps, None))
    }

    /// Append ordered pressure sensors before the first recorded sample.
    ///
    /// Existing pressure-statistics accumulators and recording capacity are
    /// retained. Reject changes after recording starts and configurations
    /// with additional velocity/intensity buffers rather than inventing
    /// historical samples or dropping an existing recording specification.
    ///
    /// # Errors
    /// Returns an error for an out-of-grid point, an active recording,
    /// or a recorder whose specification is not pressure-only.
    pub fn append_pressure_sensors_before_recording(
        &mut self,
        indices: &[(usize, usize, usize)],
        shape: (usize, usize, usize),
    ) -> KwaversResult<()> {
        if indices.is_empty() {
            return Ok(());
        }
        if self.next_step != 0 {
            return Err(KwaversError::InvalidInput(
                "Cannot add pressure sensors after recording starts".to_owned(),
            ));
        }
        if !self.record_spec.records_pressure() || self.record_spec.needs_any_velocity() {
            return Err(KwaversError::FeatureNotAvailable(
                "Adding sensors requires a pressure-only recorder".to_owned(),
            ));
        }
        if let Some(index) = indices
            .iter()
            .find(|&&(x, y, z)| x >= shape.0 || y >= shape.1 || z >= shape.2)
        {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: format!("Sensor index {index:?} is outside grid shape {shape:?}"),
                },
            ));
        }
        let rows = self
            .sensor_indices
            .len()
            .checked_add(indices.len())
            .ok_or_else(|| KwaversError::InvalidInput("Sensor count overflow".to_owned()))?;
        Self::check_pressure_size(rows, self.expected_steps)?;
        let pressure = Array2::zeros([rows, self.expected_steps]);
        self.sensor_indices.extend_from_slice(indices);
        self.pressure = Some(pressure);
        Ok(())
    }

    // ── Internal helper ──────────────────────────────────────────────────────

    /// Build a Fortran-order (x-fastest) index list from a boolean sensor mask.
    ///
    /// Returns an empty `Vec` when `sensor_mask` is `None`.
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub(super) fn build_sensor_indices<M>(
        sensor_mask: Option<&M>,
        shape: (usize, usize, usize),
    ) -> KwaversResult<Vec<(usize, usize, usize)>>
    where
        M: SensorMask3,
    {
        let Some(mask) = sensor_mask else {
            return Ok(Vec::new());
        };
        let mask_dim = mask.shape3();
        let expected_shape = [shape.0, shape.1, shape.2];
        if mask_dim != expected_shape {
            if mask_dim == [1, 1, 1] && !mask.value_at(0, 0, 0) {
                return Ok(Vec::new());
            }
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: format!(
                        "Sensor mask shape mismatch: expected {shape:?}, got {mask_dim:?}"
                    ),
                },
            ));
        }
        // Fortran-order (x-fastest) for k-Wave compatibility.
        let (nx, ny, nz) = shape;
        let mut indices = Vec::new();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if mask.value_at(i, j, k) {
                        indices.push((i, j, k));
                    }
                }
            }
        }
        Ok(indices)
    }
}
