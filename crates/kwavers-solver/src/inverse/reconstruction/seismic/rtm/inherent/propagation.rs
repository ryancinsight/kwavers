//! Forward and backward wavefield propagation for RTM.
//!
//! # Forward propagation
//! Drives a Ricker wavelet from `source_position` forward in time and
//! stores every pressure frame at its shot-data sample index.
//!
//! # Backward propagation
//! Injects receiver data at `receiver_positions` as sources in time-reversed
//! order (t = T → 0), storing receiver frames at those same sample indices.
//!
//! # Wavefield update
//! Each step delegates to [`super::wavefield::update_wavefield`], which uses
//! Moirai-backed 4th-order finite-difference stencils.
//!
//! Reference: Claerbout (1985), *Imaging the Earth's Interior*, Ch. 3.

use aequitas::systems::si::quantities::{Frequency, Pressure, Time};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_signal::DomainRickerWavelet;
use leto::{Array3, Array4};

use super::super::types::ReverseTimeMigration;

impl ReverseTimeMigration {
    /// Forward-propagate the source wavelet and store its exact time-step
    /// frames in an array of shape `(n_time_steps, nx, ny, nz)`.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn forward_propagation(
        &self,
        source_position: (usize, usize, usize),
        grid: &Grid,
        n_time_steps: usize,
    ) -> KwaversResult<Array4<f64>> {
        let mut pressure = Array3::zeros((grid.nx, grid.ny, grid.nz));
        let mut pressure_prev = Array3::zeros((grid.nx, grid.ny, grid.nz));

        let wavelet = DomainRickerWavelet::causal(
            Frequency::from_base(self.config.source_frequency_hz),
            Pressure::from_base(1.0),
        )?;
        let src_signal = wavelet.samples(Time::from_base(self.config.dt), n_time_steps)?;
        let mut forward = Array4::zeros((n_time_steps, grid.nx, grid.ny, grid.nz));

        for (t, src_val) in src_signal.enumerate() {
            pressure[[source_position.0, source_position.1, source_position.2]] += src_val;
            // The injection belongs to sample t. Save p(t) before advancing to t + dt.
            forward
                .slice_with_mut(&s![t, .., .., ..])
                .expect("invariant: RTM source time slice in range")
                .assign(&pressure);

            self.update_wavefield(&pressure, &mut pressure_prev, grid)?;
            std::mem::swap(&mut pressure, &mut pressure_prev);
        }

        Ok(forward)
    }

    /// Backward-propagate receiver data (time-reversed injection).
    ///
    /// The returned array has shape `(n_time_steps, nx, ny, nz)`, indexed
    /// by the original shot-data sample time.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn backward_propagation(
        &self,
        shot_data: &leto::Array2<f64>,
        receiver_positions: &[(usize, usize, usize)],
        grid: &Grid,
        n_time_steps: usize,
    ) -> KwaversResult<Array4<f64>> {
        let mut backward = Array4::zeros((n_time_steps, grid.nx, grid.ny, grid.nz));

        let mut pressure = Array3::zeros((grid.nx, grid.ny, grid.nz));
        let mut pressure_prev = Array3::zeros((grid.nx, grid.ny, grid.nz));

        for t in (0..n_time_steps).rev() {
            for (rec_idx, &rec_pos) in receiver_positions.iter().enumerate() {
                pressure[[rec_pos.0, rec_pos.1, rec_pos.2]] += shot_data[[rec_idx, t]];
            }

            // Save p(t) before taking the reverse step to t - dt.
            backward
                .slice_with_mut(&s![t, .., .., ..])
                .expect("invariant: RTM receiver time slice in range")
                .assign(&pressure);

            self.update_wavefield(&pressure, &mut pressure_prev, grid)?;
            std::mem::swap(&mut pressure, &mut pressure_prev);
        }

        Ok(backward)
    }
}
