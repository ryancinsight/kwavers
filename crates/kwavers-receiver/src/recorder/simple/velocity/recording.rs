//! Velocity recording kernel for [`SensorRecorder`].
//!
//! Implements [`record_velocity_step`](SensorRecorder::record_velocity_step),
//! the non-staggered collocated-velocity kernel, and the intensity accumulator.
//!
//! # Non-staggered velocity interpolation
//!
//! **Theorem (half-cell backward shift).**  The staggered velocity field
//! `u_stag`i`` is defined at half-integer grid positions `(i + ½)·Δx`.  The
//! pressure-grid collocated value at integer position `i·Δx` is
//!
//! ```text
//!   u_ns`i` = (u_stag[i-1] + u_stag`i`) / 2,   i ≥ 1
//!   u_ns[0] = u_stag[0] / 2                      (ghost cell = 0)
//! ```
//!
//! Evaluating this expression directly at each sensor position is algebraically
//! identical to materialising the full collocated field and sampling it, but
//! avoids a full-grid transient allocation.
//!
//! # Acoustic intensity
//!
//! **Theorem (instantaneous intensity).**  The acoustic intensity vector at
//! sensor position `s` and time step `n` is
//!
//! ```text
//!   I(s, n) = p(s, n) · u(s, n)
//! ```
//!
//! where `p(s, n)` is already stored in `pressure[[row, col]]` by the preceding
//! `record_step` call, and `u(s, n)` is the staggered velocity component.

use super::super::SensorRecorder;
use crate::recorder::velocity_statistics::VelocityArray3Access;
use kwavers_core::error::KwaversResult;
use leto::{Array1, Array2};

#[doc(hidden)]
pub trait VelocitySamples3 {
    fn value_at(&self, i: usize, j: usize, k: usize) -> f64;
}

impl VelocitySamples3 for leto::Array3<f64> {
    fn value_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self[[i, j, k]]
    }
}

impl SensorRecorder {
    /// Record one time step of velocity data with the legacy local arithmetic
    /// collocation kernel for non-spectral callers.
    ///
    /// Samples staggered velocity at sensor positions for time-series recording
    /// and updates per-component statistics accumulators. Must be called
    /// immediately after [`record_step`](SensorRecorder::record_step) so that
    /// a single pending velocity transaction exists. Duplicate calls and
    /// calls after the trace capacity is exhausted cannot overwrite samples.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn record_velocity_step<U>(&mut self, ux: &U, uy: &U, uz: &U) -> KwaversResult<()>
    where
        U: VelocitySamples3 + VelocityArray3Access,
    {
        self.record_velocity_step_with_collocation(ux, uy, uz, |axis, field, indices, buf, col| {
            for (row, &(i, j, k)) in indices.iter().enumerate() {
                buf[[row, col]] = sample_collocated_velocity(field, axis, i, j, k);
            }
        })
    }

    /// Record raw and independently collocated velocity using a solver-owned
    /// spatial sampling kernel. The kernel runs only for requested components.
    /// # Errors
    /// Propagates recorder errors.
    pub fn record_velocity_step_with_collocation<U, F>(
        &mut self,
        ux: &U,
        uy: &U,
        uz: &U,
        mut collocate: F,
    ) -> KwaversResult<()>
    where
        U: VelocitySamples3 + VelocityArray3Access,
        F: FnMut(usize, &U, &[(usize, usize, usize)], &mut Array2<f64>, usize),
    {
        let Some(col) = self.pending_velocity_step.take() else {
            return Ok(());
        };
        // Full-grid statistics (O(N^3), provider-parallelized inside accumulator).
        if let Some(ref mut s) = self.ux_stats {
            s.update(ux);
        }
        if let Some(ref mut s) = self.uy_stats {
            s.update(uy);
        }
        if let Some(ref mut s) = self.uz_stats {
            s.update(uz);
        }

        if self.sensor_indices.is_empty() || col >= self.expected_steps {
            return Ok(());
        }

        // Staggered velocity time series.
        if let Some(ref mut buf) = self.ux_data {
            for (row, &(i, j, k)) in self.sensor_indices.iter().enumerate() {
                buf[[row, col]] = ux.value_at(i, j, k);
            }
        }
        if let Some(ref mut buf) = self.uy_data {
            for (row, &(i, j, k)) in self.sensor_indices.iter().enumerate() {
                buf[[row, col]] = uy.value_at(i, j, k);
            }
        }
        if let Some(ref mut buf) = self.uz_data {
            for (row, &(i, j, k)) in self.sensor_indices.iter().enumerate() {
                buf[[row, col]] = uz.value_at(i, j, k);
            }
        }

        // The selected collocation kernel writes only the distinct output.
        for (axis, (field, data)) in [
            (ux, &mut self.ux_non_staggered_data),
            (uy, &mut self.uy_non_staggered_data),
            (uz, &mut self.uz_non_staggered_data),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(buf) = data {
                collocate(axis, field, &self.sensor_indices, buf, col);
            }
        }

        // Acoustic intensity accumulation.
        if !self.spectral_intensity && self.record_spec.records_intensity_x() {
            record_intensity_component(
                self.pressure.as_ref(),
                &mut self.ix_data,
                &mut self.ix_sum,
                ux,
                &self.sensor_indices,
                col,
            );
        }
        if !self.spectral_intensity && self.record_spec.records_intensity_y() {
            record_intensity_component(
                self.pressure.as_ref(),
                &mut self.iy_data,
                &mut self.iy_sum,
                uy,
                &self.sensor_indices,
                col,
            );
        }
        if !self.spectral_intensity && self.record_spec.records_intensity_z() {
            record_intensity_component(
                self.pressure.as_ref(),
                &mut self.iz_data,
                &mut self.iz_sum,
                uz,
                &self.sensor_indices,
                col,
            );
        }

        Ok(())
    }
}

// ── Module-level helpers ──────────────────────────────────────────────────────

/// Sample a staggered velocity component at a pressure-grid position.
///
/// Applies the half-cell backward interpolation `u_ns`i` = (u[i-1] + u`i`) / 2`
/// with ghost cell = 0 at the lower boundary.  Direct sensor-position evaluation
/// is algebraically identical to materialising the full collocated field and
/// sampling it, but eliminates the full-grid transient allocation.
#[inline]
fn sample_collocated_velocity<U: VelocitySamples3>(
    u: &U,
    axis: usize,
    i: usize,
    j: usize,
    k: usize,
) -> f64 {
    let current = u.value_at(i, j, k);
    let previous = match axis {
        0 if i > 0 => u.value_at(i - 1, j, k),
        1 if j > 0 => u.value_at(i, j - 1, k),
        2 if k > 0 => u.value_at(i, j, k - 1),
        _ => 0.0,
    };
    0.5 * (previous + current)
}

/// Accumulate one intensity component into the time-series buffer and running sum.
///
/// The pressure value is read from the already-recorded `pressure` column `col`
/// (populated by the preceding `record_step` call), then multiplied by the
/// velocity component at each sensor grid point.
fn record_intensity_component<U: VelocitySamples3>(
    pressure: Option<&Array2<f64>>,
    data: &mut Option<Array2<f64>>,
    sum: &mut Option<Array1<f64>>,
    velocity: &U,
    sensor_indices: &[(usize, usize, usize)],
    col: usize,
) {
    let Some(pressure) = pressure else {
        return;
    };

    for (row, &(i, j, k)) in sensor_indices.iter().enumerate() {
        let intensity = pressure[[row, col]] * velocity.value_at(i, j, k);
        if let Some(buf) = data.as_mut() {
            buf[[row, col]] = intensity;
        }
        if let Some(total) = sum.as_mut() {
            total[row] += intensity;
        }
    }
}
