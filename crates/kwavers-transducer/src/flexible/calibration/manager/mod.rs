//! Calibration manager for flexible transducer arrays.

use super::types::{CalibrationData, CalibrationQualityMetrics, GeometrySnapshot, KalmanState};
use aequitas::systems::si::quantities::{Dimensionless, Length, Time};
use aequitas::systems::si::units::{Meter, Second};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::{Array1, Array2, Array3};
use leto_ops::application::linalg::col_piv_qr;

mod acoustic;
mod kalman;

/// Calibration manager for flexible arrays
#[derive(Debug)]
pub struct CalibrationManager {
    /// Stored calibration data
    pub data: CalibrationData,
    /// Kalman filter state for tracking
    pub(super) kalman_state: Option<KalmanState>,
    /// Last calibration timestamp
    pub(super) last_calibration_time: f64,
}

impl Default for CalibrationManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CalibrationManager {
    /// Create a new calibration manager
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: CalibrationData {
                geometry_history: Vec::new(),
                quality_metrics: CalibrationQualityMetrics {
                    position_uncertainty: Length::from_unit::<Meter>(1e-3),
                    orientation_uncertainty: aequitas::systems::si::quantities::Angle::from_base(
                        1e-2,
                    ),
                    confidence: Dimensionless::from_base(0.0),
                },
                reference_geometry: None,
            },
            kalman_state: None,
            last_calibration_time: 0.0,
        }
    }

    /// Perform self-calibration using acoustic reflections.
    ///
    /// `pressure_field` is sampled on `grid`; echo peaks are detected (see
    /// `extract_peaks`) at the half-wavelength separation `λ/2 = c/(2f)`,
    /// converted to physical coordinates \[m\] with
    /// [`Grid::indices_to_coordinates`], and matched to `known_reflectors`,
    /// which are positions \[m\] in the same frame.
    ///
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::InvalidInput`] if the
    ///   field shape differs from the grid, or `frequency` or `sound_speed` is
    ///   not positive and finite.
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    pub fn self_calibrate(
        &mut self,
        pressure_field: &Array3<f64>,
        grid: &Grid,
        known_reflectors: &[[f64; 3]],
        frequency: f64,
        sound_speed: f64,
    ) -> KwaversResult<Array2<f64>> {
        let invalid = |reason: String| kwavers_core::error::KwaversError::InvalidInput(reason);
        if pressure_field.shape() != [grid.nx, grid.ny, grid.nz] {
            return Err(invalid(format!(
                "pressure field shape {:?} differs from grid {:?}",
                pressure_field.shape(),
                [grid.nx, grid.ny, grid.nz]
            )));
        }
        for (name, value) in [("frequency", frequency), ("sound speed", sound_speed)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(format!(
                    "{name} must be positive and finite, got {value}"
                )));
            }
        }
        let wavelength = sound_speed / frequency;

        let peaks = Self::extract_peaks(pressure_field, grid, wavelength);
        let correspondences = Self::match_reflectors(&peaks, known_reflectors)?;
        let positions = Self::estimate_positions(&correspondences, known_reflectors)?;

        self.data.reference_geometry = Some(positions.clone());
        self.update_quality_metrics(&positions, &correspondences);

        Ok(positions)
    }

    /// Position \[m\] of a point from its ranges `measurements[i]` \[m\] to
    /// `reflectors[i]` \[m\], by linear least squares.
    ///
    /// Subtracting the reference range equation `|x − p_0|² = d_0²` from
    /// `|x − p_i|² = d_i²` gives the linear system
    /// `2(p_i − p_0)·x = |p_i|² − |p_0|² − d_i² + d_0²`, `i = 1…n−1`
    /// (Caffery 2000, "A new approach to the geometry of TOA location", IEEE
    /// VTC Fall, §II), solved by rank-revealing column-pivoted QR
    /// (`leto_ops::application::linalg::col_piv_qr`). Exact ranges return the
    /// exact position (#1359).
    ///
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::InvalidInput`] if fewer
    ///   than 4 reflectors or fewer ranges than reflectors are given, or a
    ///   range is non-finite.
    /// - Returns [`kwavers_core::error::KwaversError::Numerical`] if the
    ///   reflectors are coplanar (rank-deficient system) or a reflector
    ///   coordinate is non-finite.
    pub fn triangulate_position(
        &self,
        measurements: &[f64],
        reflectors: &[[f64; 3]],
    ) -> KwaversResult<[f64; 3]> {
        let n = reflectors.len();
        if n < 4 || measurements.len() < n {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "Insufficient measurements for triangulation".to_owned(),
            ));
        }
        if !measurements[..n].iter().all(|d| d.is_finite()) {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "Triangulation ranges must be finite".to_owned(),
            ));
        }

        let norm_sq = |p: &[f64; 3]| p[2].mul_add(p[2], p[0].mul_add(p[0], p[1] * p[1]));
        let (p0, d0) = (&reflectors[0], measurements[0]);
        let mut a_matrix = Array2::zeros([n - 1, 3]);
        let mut b_vector = Array1::zeros([n - 1]);
        for (row, (p, &d)) in reflectors.iter().zip(measurements).enumerate().skip(1) {
            for axis in 0..3 {
                a_matrix[[row - 1, axis]] = 2.0 * (p[axis] - p0[axis]);
            }
            b_vector[[row - 1]] = d0.mul_add(d0, d.mul_add(-d, norm_sq(p) - norm_sq(p0)));
        }

        let solver_failed = |reason: String| {
            kwavers_core::error::KwaversError::Numerical(
                kwavers_core::error::NumericalError::SolverFailed {
                    method: "Column-pivoted QR least squares".to_owned(),
                    reason,
                },
            )
        };
        let solution = col_piv_qr(&a_matrix.view())
            .and_then(|qr| qr.solve_least_squares(&b_vector.view()))
            .map_err(|err| solver_failed(err.to_string()))?;
        Ok([solution[0], solution[1], solution[2]])
    }

    /// Process external tracking data with Kalman filtering.
    ///
    /// Each frame supplies its own nonnegative position standard deviation
    /// in metres. A first sample at zero observes the initial prior directly.
    /// Positive initial times retain the transition from the zero epoch.
    ///
    /// # Errors
    /// Rejects malformed or non-finite data, changes in element count,
    /// invalid noise, negative or non-increasing times, and numerical failures.
    /// A rejected frame leaves the estimate, history and clock unchanged.
    pub fn process_external_tracking(
        &mut self,
        tracking_data: &Array2<f64>,
        measurement_noise: f64,
        timestamp: f64,
    ) -> KwaversResult<Array2<f64>> {
        let mut output = Array2::zeros(tracking_data.shape());
        self.process_external_tracking_into(
            tracking_data,
            measurement_noise,
            timestamp,
            &mut output,
        )?;
        Ok(output)
    }

    /// Track a synchronous frame using caller-owned position storage.
    ///
    /// The manager appends an independent history snapshot on success.
    /// A failed update leaves the output and the committed estimate untouched.
    ///
    /// # Errors
    /// As for [`Self::process_external_tracking`]. The output shape must match the input.
    pub fn process_external_tracking_into(
        &mut self,
        tracking_data: &Array2<f64>,
        measurement_noise: f64,
        timestamp: f64,
        output: &mut Array2<f64>,
    ) -> KwaversResult<()> {
        if output.shape() != tracking_data.shape() {
            return Err(kwavers_core::error::KwaversError::Shape(
                "tracking output shape mismatch".to_owned(),
            ));
        }
        self.kalman_filter_update(tracking_data, measurement_noise, timestamp, output)?;
        let num_elements = tracking_data.shape()[0];
        self.data.geometry_history.push(GeometrySnapshot {
            timestamp: Time::from_unit::<Second>(timestamp),
            positions: output.clone(),
            confidence: Array1::from_elem([num_elements], 1.0 / (1.0 + measurement_noise)),
        });
        self.last_calibration_time = timestamp;
        Ok(())
    }

    /// Get calibration confidence from the last geometry snapshot.
    #[must_use]
    pub fn get_confidence(&self) -> Dimensionless<f64> {
        if let Some(last_snapshot) = self.data.geometry_history.last() {
            {
                let c = &last_snapshot.confidence;
                Dimensionless::from_base(c.iter().sum::<f64>() / c.shape()[0] as f64)
            }
        } else {
            Dimensionless::from_base(0.0)
        }
    }

    /// Borrow calibration data.
    #[must_use]
    pub fn data(&self) -> &CalibrationData {
        &self.data
    }
}

#[cfg(test)]
mod tests;
