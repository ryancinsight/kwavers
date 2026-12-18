//! Calibration manager for flexible transducer arrays.

use super::types::{CalibrationData, CalibrationQualityMetrics, GeometrySnapshot, KalmanState};
use aequitas::systems::si::quantities::{Dimensionless, Length, Time};
use aequitas::systems::si::units::{Meter, Second};
use kwavers_core::error::KwaversResult;
use leto::{Array1, Array2, Array3};
use leto_ops::MatrixProduct;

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
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn self_calibrate(
        &mut self,
        pressure_field: &Array3<f64>,
        known_reflectors: &[[f64; 3]],
        frequency: f64,
        sound_speed: f64,
    ) -> KwaversResult<Array2<f64>> {
        let wavelength = sound_speed / frequency;
        let [_nx, _ny, _nz] = pressure_field.shape();

        let peaks = Self::extract_peaks(pressure_field, wavelength)?;
        let correspondences = Self::match_reflectors(&peaks, known_reflectors)?;
        let positions = Self::estimate_positions(&correspondences, known_reflectors)?;

        self.data.reference_geometry = Some(positions.clone());
        self.update_quality_metrics(&positions, &correspondences);

        Ok(positions)
    }

    /// Triangulate position from multiple measurements using least-squares.
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::InvalidInput`] if fewer than 4 reflectors.
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    /// # Panics
    ///
    /// Panics only if the array backend rejects the dimensionally valid
    /// transpose or matrix product constructed from the validated inputs.
    ///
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

        let mut a_matrix = Array2::zeros([n - 1, 3]);
        let mut b_vector = Array1::zeros([n - 1]);

        let ref_pos = &reflectors[0];
        let ref_dist = measurements[0];

        for i in 1..n {
            let pos = &reflectors[i];
            let dist_diff = measurements[i] - ref_dist;

            a_matrix[[i - 1, 0]] = 2.0 * (pos[0] - ref_pos[0]);
            a_matrix[[i - 1, 1]] = 2.0 * (pos[1] - ref_pos[1]);
            a_matrix[[i - 1, 2]] = 2.0 * (pos[2] - ref_pos[2]);

            b_vector[[i - 1]] = dist_diff.mul_add(
                dist_diff,
                -pos[2].mul_add(pos[2], pos[0].mul_add(pos[0], pos[1] * pos[1])),
            ) + ref_pos[2].mul_add(
                ref_pos[2],
                ref_pos[0].mul_add(ref_pos[0], ref_pos[1] * ref_pos[1]),
            );
        }

        let a_t = a_matrix.transpose([1, 0]).unwrap();
        let at_a = a_t.matmul(&a_matrix).unwrap();
        let at_b = {
            let m = a_t.shape()[0];
            let mut result = Array1::zeros([m]);
            for i in 0..m {
                let mut sum = 0.0;
                for j in 0..a_t.shape()[1] {
                    sum += a_t[[i, j]] * b_vector[j];
                }
                result[i] = sum;
            }
            result
        };

        let solution = solve_linear_system(&at_a, &at_b).ok_or(
            kwavers_core::error::KwaversError::Numerical(
                kwavers_core::error::NumericalError::SolverFailed {
                    method: "Gaussian elimination".to_owned(),
                    reason: "Singular matrix in triangulation".to_owned(),
                },
            ),
        )?;

        Ok(solution)
    }

    /// Process external tracking data with Kalman filtering.
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn process_external_tracking(
        &mut self,
        tracking_data: &Array2<f64>,
        measurement_noise: f64,
        timestamp: f64,
    ) -> KwaversResult<Array2<f64>> {
        let dt = timestamp - self.last_calibration_time;
        let num_elements = tracking_data.shape()[0];

        if self.kalman_state.is_none() {
            self.initialize_kalman_filter(num_elements, measurement_noise)?;
        }

        let filtered_positions = self.kalman_filter_update(tracking_data, dt)?;

        self.data.geometry_history.push(GeometrySnapshot {
            timestamp: Time::from_unit::<Second>(timestamp),
            positions: filtered_positions.clone(),
            confidence: {
                let scale = 1.0 / (1.0 + measurement_noise);
                let mut arr = Array1::ones([num_elements]);
                for x in arr.iter_mut() {
                    *x *= scale;
                }
                arr
            },
        });

        self.last_calibration_time = timestamp;

        Ok(filtered_positions)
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

fn solve_linear_system(a: &Array2<f64>, b: &Array1<f64>) -> Option<[f64; 3]> {
    if a.shape()[0] != 3 || a.shape()[1] != 3 || b.shape()[0] != 3 {
        return None;
    }

    let mut aug = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            aug[i][j] = a[[i, j]];
        }
        aug[i][3] = b[i];
    }

    let eps = 1e-15;
    for i in 0..3 {
        let mut pivot = i;
        let mut max_abs = aug[i][i].abs();
        for (r, row) in aug.iter().enumerate().skip(i + 1) {
            let cand = row[i].abs();
            if cand > max_abs {
                max_abs = cand;
                pivot = r;
            }
        }
        if max_abs <= eps {
            return None;
        }
        if pivot != i {
            aug.swap(i, pivot);
        }

        let diag = aug[i][i];
        for v in aug[i].iter_mut().skip(i) {
            *v /= diag;
        }

        for r in 0..3 {
            if r == i {
                continue;
            }
            let factor = aug[r][i];
            if factor.abs() <= eps {
                continue;
            }
            let row_i = aug[i];
            for (c, v) in aug[r].iter_mut().enumerate().skip(i) {
                *v -= factor * row_i[c];
            }
        }
    }

    Some([aug[0][3], aug[1][3], aug[2][3]])
}

#[cfg(test)]
mod tests;
