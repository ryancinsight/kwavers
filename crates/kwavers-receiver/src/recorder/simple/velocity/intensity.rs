//! Acoustic intensity time-series and time-average accessors for [`SensorRecorder`].
//!
//! Acoustic intensity at sensor position `s` and time step `n` is:
//!
//! ```text
//!   I_x(s, n) = p(s, n) · u_x(s, n)
//!   I_y(s, n) = p(s, n) · u_y(s, n)
//!   I_z(s, n) = p(s, n) · u_z(s, n)
//! ```
//!
//! The time-averaged intensity accumulates the running sum
//! `Σ_{n} p(s,n)·u(s,n)` and divides by the recorded step count on extraction,
//! matching k-Wave's `'Ix'`, `'Iy'`, `'Iz'`, `'I_avg_x'`, `'I_avg_y'`, `'I_avg_z'`
//! record fields.

use super::super::SensorRecorder;
use crate::recorder::fields::SensorRecordField as F;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::{fft_1d_complex_slice_inplace, ifft_1d_complex_slice_inplace, Complex64};
use leto::{Array1, Array2, ArrayView2};
use std::f64::consts::PI;

/// Intensity time series and per-sensor mean for a recorded time window.
pub type IntensityWindow = (Option<Array2<f64>>, Option<Array1<f64>>);

impl SensorRecorder {
    /// Enable the PSTD/k-Wave intensity contract before the first velocity
    /// sample. Spatially collocated half-step velocity is retained until the
    /// requested time window is known. No duplicate trace is stored when the
    /// corresponding non-staggered channel is also requested.
    ///
    /// # Errors
    /// Rejects activation after velocity history may already have been lost.
    pub fn enable_spectral_intensity(&mut self) -> KwaversResult<()> {
        if self.spectral_intensity
            || !self.record_spec.needs_intensity()
            || self.sensor_indices.is_empty()
        {
            return Ok(());
        }
        if self.next_step > 0 && self.pending_velocity_step != Some(0) {
            return Err(KwaversError::InvalidInput(
                "spectral intensity must be configured before the first velocity sample".to_owned(),
            ));
        }

        let shape = [self.sensor_indices.len(), self.expected_steps];
        for (requested, velocity, intensity, sum) in [
            (
                self.record_spec.records_intensity_x(),
                &mut self.ux_non_staggered_data,
                &mut self.ix_data,
                &mut self.ix_sum,
            ),
            (
                self.record_spec.records_intensity_y(),
                &mut self.uy_non_staggered_data,
                &mut self.iy_data,
                &mut self.iy_sum,
            ),
            (
                self.record_spec.records_intensity_z(),
                &mut self.uz_non_staggered_data,
                &mut self.iz_data,
                &mut self.iz_sum,
            ),
        ] {
            if requested {
                // Reuse the former intensity allocation when one exists.
                if velocity.is_none() {
                    *velocity = Some(intensity.take().unwrap_or_else(|| Array2::zeros(shape)));
                } else {
                    *intensity = None;
                }
                *sum = None;
            }
        }
        self.spectral_intensity = true;
        Ok(())
    }

    /// Derive PSTD intensity from the returned sensor window, using the same
    /// periodic temporal half-step Fourier interpolant as k-wave-python.
    /// DC is retained and real projection removes the even-length Nyquist
    /// mode. The average is over exactly `start..end`, not the hidden prefix
    /// or extra IVP propagation sample.
    ///
    /// # Errors
    /// Rejects invalid axes, windows, or missing required stored samples.
    pub fn spectral_intensity_window(
        &self,
        axis: usize,
        start: usize,
        end: usize,
    ) -> KwaversResult<IntensityWindow> {
        let (requested, series_requested, velocity) = match axis {
            0 => (
                self.record_spec.records_intensity_x(),
                self.record_spec.contains(F::IntensityX),
                self.ux_non_staggered_data.as_ref(),
            ),
            1 => (
                self.record_spec.records_intensity_y(),
                self.record_spec.contains(F::IntensityY),
                self.uy_non_staggered_data.as_ref(),
            ),
            2 => (
                self.record_spec.records_intensity_z(),
                self.record_spec.contains(F::IntensityZ),
                self.uz_non_staggered_data.as_ref(),
            ),
            _ => {
                return Err(KwaversError::InvalidInput(
                    "invalid intensity axis".to_owned(),
                ))
            }
        };
        if !requested {
            return Ok((None, None));
        }
        if start > end || end > self.next_step {
            return Err(KwaversError::InvalidInput(
                "invalid intensity recording window".to_owned(),
            ));
        }
        let rows = self.sensor_indices.len();
        let n = end - start;
        let mut data = series_requested.then(|| Array2::zeros([rows, n]));
        let mut avg = Array1::zeros([rows]);
        if rows == 0 || n == 0 {
            return Ok((data, Some(avg)));
        }
        if !self.spectral_intensity {
            return Err(KwaversError::InvalidInput(
                "spectral intensity not configured".to_owned(),
            ));
        }
        let velocity = velocity.ok_or_else(|| {
            KwaversError::InvalidInput(
                "collocated intensity velocity history is missing".to_owned(),
            )
        })?;
        let pressure = self.pressure.as_ref().ok_or_else(|| {
            KwaversError::InvalidInput("intensity pressure history is missing".to_owned())
        })?;
        let phases: Vec<_> = (0..n)
            .map(|i| {
                if n % 2 == 0 && i == n / 2 {
                    return Complex64::new(0.0, 0.0);
                }
                let m = if i <= n / 2 {
                    i as f64
                } else {
                    i as f64 - n as f64
                };
                let phase = PI * m / n as f64;
                Complex64::new(phase.cos(), phase.sin())
            })
            .collect();
        // One time-spectrum scratch, reused for each sensor row.
        let mut line = vec![Complex64::new(0.0, 0.0); n];
        for row in 0..rows {
            for (offset, value) in line.iter_mut().enumerate() {
                *value = Complex64::new(velocity[[row, start + offset]], 0.0);
            }
            if n > 1 {
                fft_1d_complex_slice_inplace(&mut line);
                for (value, phase) in line.iter_mut().zip(&phases) {
                    *value *= *phase;
                }
                ifft_1d_complex_slice_inplace(&mut line);
            }
            let mut sum = 0.0;
            for (offset, value) in line.iter().enumerate() {
                let intensity = pressure[[row, start + offset]] * value.re;
                if let Some(series) = &mut data {
                    series[[row, offset]] = intensity;
                }
                sum += intensity;
            }
            avg[row] = sum / n as f64;
        }
        Ok((data, Some(avg)))
    }

    // ── ix / iy / iz time series ──────────────────────────────────────────────

    /// Acoustic x-intensity time series: `Ix = p * ux`.
    #[must_use]
    pub fn extract_ix_data(&self) -> Option<Array2<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(0, 0, self.next_step).ok()?.0;
        }
        self.ix_data.clone()
    }

    /// Borrow x-intensity time-series data without cloning for collocated
    /// input mode. For spectral PSTD use `spectral_intensity_window`.
    #[must_use]
    pub fn recorded_ix_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.ix_data.as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    /// Acoustic y-intensity time series: `Iy = p * uy`.
    #[must_use]
    pub fn extract_iy_data(&self) -> Option<Array2<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(1, 0, self.next_step).ok()?.0;
        }
        self.iy_data.clone()
    }

    /// Borrow y-intensity time-series data without cloning for collocated
    /// input mode. For spectral PSTD use `spectral_intensity_window`.
    #[must_use]
    pub fn recorded_iy_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.iy_data.as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    /// Acoustic z-intensity time series: `Iz = p * uz`.
    #[must_use]
    pub fn extract_iz_data(&self) -> Option<Array2<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(2, 0, self.next_step).ok()?.0;
        }
        self.iz_data.clone()
    }

    /// Borrow z-intensity time-series data without cloning for collocated
    /// input mode. For spectral PSTD use `spectral_intensity_window`.
    #[must_use]
    pub fn recorded_iz_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.iz_data.as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    // ── time-averaged intensity ───────────────────────────────────────────────

    /// Time-averaged x-intensity: `<p * ux>_t`.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    #[must_use]
    pub fn extract_i_avg_x(&self) -> Option<Array1<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(0, 0, self.next_step).ok()?.1;
        }
        Some(self.average_intensity(self.ix_sum.as_ref()?))
    }

    /// Fill caller-owned storage with time-averaged x-intensity.
    ///
    /// This avoids allocating a new `Array1` on repeated diagnostic reads.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn fill_i_avg_x(&self, out: &mut Array1<f64>) -> KwaversResult<()> {
        if self.spectral_intensity {
            let (_, avg) = self.spectral_intensity_window(0, 0, self.next_step)?;
            let avg = avg.ok_or_else(|| {
                KwaversError::InvalidInput("I_avg_x was not requested".to_owned())
            })?;
            if out.len() != avg.len() {
                return Err(KwaversError::DimensionMismatch(
                    "intensity average output length mismatch".to_owned(),
                ));
            }
            for (dst, src) in out.iter_mut().zip(avg.iter()) {
                *dst = *src;
            }
            return Ok(());
        }
        self.fill_average_intensity_component(self.ix_sum.as_ref(), out, "I_avg_x")
    }

    /// Time-averaged y-intensity: `<p * uy>_t`.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    #[must_use]
    pub fn extract_i_avg_y(&self) -> Option<Array1<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(1, 0, self.next_step).ok()?.1;
        }
        Some(self.average_intensity(self.iy_sum.as_ref()?))
    }

    /// Fill caller-owned storage with time-averaged y-intensity.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn fill_i_avg_y(&self, out: &mut Array1<f64>) -> KwaversResult<()> {
        if self.spectral_intensity {
            let (_, avg) = self.spectral_intensity_window(1, 0, self.next_step)?;
            let avg = avg.ok_or_else(|| {
                KwaversError::InvalidInput("I_avg_y was not requested".to_owned())
            })?;
            if out.len() != avg.len() {
                return Err(KwaversError::DimensionMismatch(
                    "intensity average output length mismatch".to_owned(),
                ));
            }
            for (dst, src) in out.iter_mut().zip(avg.iter()) {
                *dst = *src;
            }
            return Ok(());
        }
        self.fill_average_intensity_component(self.iy_sum.as_ref(), out, "I_avg_y")
    }

    /// Time-averaged z-intensity: `<p * uz>_t`.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    #[must_use]
    pub fn extract_i_avg_z(&self) -> Option<Array1<f64>> {
        if self.spectral_intensity {
            return self.spectral_intensity_window(2, 0, self.next_step).ok()?.1;
        }
        Some(self.average_intensity(self.iz_sum.as_ref()?))
    }

    /// Fill caller-owned storage with time-averaged z-intensity.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn fill_i_avg_z(&self, out: &mut Array1<f64>) -> KwaversResult<()> {
        if self.spectral_intensity {
            let (_, avg) = self.spectral_intensity_window(2, 0, self.next_step)?;
            let avg = avg.ok_or_else(|| {
                KwaversError::InvalidInput("I_avg_z was not requested".to_owned())
            })?;
            if out.len() != avg.len() {
                return Err(KwaversError::DimensionMismatch(
                    "intensity average output length mismatch".to_owned(),
                ));
            }
            for (dst, src) in out.iter_mut().zip(avg.iter()) {
                *dst = *src;
            }
            return Ok(());
        }
        self.fill_average_intensity_component(self.iz_sum.as_ref(), out, "I_avg_z")
    }

    // ── private helpers ───────────────────────────────────────────────────────

    /// Divide a running intensity sum by the number of recorded steps.
    ///
    /// Returns a zero vector before any step has been recorded.
    pub(super) fn average_intensity(&self, sum: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::zeros([sum.len()]);
        let _ = self.fill_average_intensity(sum, &mut out);
        out
    }

    fn fill_average_intensity_component(
        &self,
        sum: Option<&Array1<f64>>,
        out: &mut Array1<f64>,
        field: &str,
    ) -> KwaversResult<()> {
        let Some(sum) = sum else {
            return Err(KwaversError::InvalidInput(format!(
                "{field} was not requested by SensorRecordSpec"
            )));
        };
        self.fill_average_intensity(sum, out)
    }

    fn fill_average_intensity(
        &self,
        sum: &Array1<f64>,
        out: &mut Array1<f64>,
    ) -> KwaversResult<()> {
        if out.len() != sum.len() {
            return Err(KwaversError::DimensionMismatch(format!(
                "intensity average output length {} != sensor count {}",
                out.len(),
                sum.len()
            )));
        }

        if self.next_step == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let inv_steps = 1.0 / self.next_step as f64;
        for (dst, &value) in out.iter_mut().zip(sum.iter()) {
            *dst = value * inv_steps;
        }
        Ok(())
    }
}
