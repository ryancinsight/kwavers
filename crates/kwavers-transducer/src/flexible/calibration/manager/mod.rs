//! Calibration manager for flexible transducer arrays.

use super::types::{CalibrationData, CalibrationQualityMetrics, GeometrySnapshot, KalmanState};
use super::{calibration_epoch, Dimensionless, Instant, Length, Point, Position};
use aequitas_tracking::systems::si::units::Meter;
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
    pub(super) last_calibration_time: Instant<f64>,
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
                    orientation_uncertainty:
                        aequitas_tracking::systems::si::quantities::Angle::from_base(1e-2),
                    confidence: Dimensionless::from_base(0.0),
                },
                reference_geometry: None,
            },
            kalman_state: None,
            last_calibration_time: calibration_epoch(),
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

        // Acoustic QR and the mesh use dense SI metres (ADR 070).
        self.data.reference_geometry = Some(
            (0..positions.shape()[0])
                .map(|i| core::array::from_fn(|j| Position::from_base(positions[[i, j]])))
                .collect(),
        );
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
    ///
    /// A duration cannot substitute for the acquisition instant.
    /// ```compile_fail,E0308
    /// use kwavers_transducer::flexible::calibration::*;
    /// fn bad(m: &mut CalibrationManager, z: &[Point], s: Length<f64>, dt: Time<f64>) {
    ///     let _ = m.process_external_tracking(z, s, dt);
    /// }
    /// ```
    /// ```compile_fail,E0308
    /// use kwavers_transducer::flexible::calibration::*;
    /// fn bad(m: &mut CalibrationManager, z: &[Point], s: Length<f64>, t: Instant<f64>) {
    ///     let _ = m.process_external_tracking(z, t, s);
    /// }
    /// ```
    /// ```compile_fail,E0308
    /// use kwavers_transducer::flexible::calibration::*;
    /// fn bad(m: &mut CalibrationManager, z: &[[Length<f64>; 3]], s: Length<f64>, t: Instant<f64>) {
    ///     let _ = m.process_external_tracking(z, s, t);
    /// }
    /// ```
    pub fn process_external_tracking(
        &mut self,
        tracking_data: &[Point],
        measurement_noise: Length<f64>,
        timestamp: Instant<f64>,
    ) -> KwaversResult<Vec<Point>> {
        Ok(self
            .track_snapshot(tracking_data, measurement_noise, timestamp)?
            .positions
            .clone())
    }

    /// Track into caller-owned storage. Rejection leaves output and prior untouched.
    ///
    /// # Errors
    /// As for [`Self::process_external_tracking`]. Input and output lengths must agree.
    pub fn process_external_tracking_into(
        &mut self,
        tracking_data: &[Point],
        measurement_noise: Length<f64>,
        timestamp: Instant<f64>,
        output: &mut [Point],
    ) -> KwaversResult<()> {
        if output.len() != tracking_data.len() {
            return Err(kwavers_core::error::KwaversError::Shape(
                "tracking output shape mismatch".to_owned(),
            ));
        }
        let frame = self.track_snapshot(tracking_data, measurement_noise, timestamp)?;
        output.copy_from_slice(&frame.positions);
        Ok(())
    }

    // The array can consume this independent snapshot directly into its SI mesh.
    pub(in crate::flexible) fn track_snapshot(
        &mut self,
        tracking_data: &[Point],
        measurement_noise: Length<f64>,
        timestamp: Instant<f64>,
    ) -> KwaversResult<&GeometrySnapshot> {
        let positions = self.kalman_filter_update(tracking_data, measurement_noise, timestamp)?;
        // Preserve the original metre-based score. It is not a probability.
        const REFERENCE: Length<f64> = Length::from_base(1.0);
        let ratio: Dimensionless<f64> = measurement_noise / REFERENCE;
        let one = Dimensionless::from_base(1.0);
        let confidence = one / (one + ratio);
        self.data.geometry_history.push(GeometrySnapshot {
            timestamp,
            positions,
            confidence: vec![confidence; tracking_data.len()],
        });
        self.last_calibration_time = timestamp;
        Ok(self
            .data
            .geometry_history
            .last()
            .expect("just appended a snapshot"))
    }

    /// Mean confidence of the most recent snapshot, or zero without observations.
    #[must_use]
    pub fn get_confidence(&self) -> Dimensionless<f64> {
        let Some(frame) = self
            .data
            .geometry_history
            .last()
            .filter(|s| !s.confidence.is_empty())
        else {
            return Dimensionless::from_base(0.0);
        };
        let sum = frame.confidence.iter().map(|x| x.into_base()).sum::<f64>();
        Dimensionless::from_base(sum / frame.confidence.len() as f64)
    }

    /// Borrow calibration data.
    #[must_use]
    pub fn data(&self) -> &CalibrationData {
        &self.data
    }
}

#[cfg(test)]
mod tests;
