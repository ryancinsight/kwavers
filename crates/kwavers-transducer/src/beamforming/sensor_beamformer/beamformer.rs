//! `SensorBeamformer` — geometry-aware delay, apodization, and steering for sensor arrays.

use super::types::{BeamformerWindowType, SensorProcessingParams};
use aequitas::systems::si::quantities::{Angle, Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond, Radian};
use eunomia::Complex;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::ApodizationType;
use kwavers_receiver::array::SensorArray;
use kwavers_receiver::grid_sampling::GridSensorSet;
use leto::Array2;

/// Sensor-specific beamforming interface tied to hardware array geometry.
#[derive(Debug, Clone)]
pub struct SensorBeamformer {
    /// Cached 3-D sensor positions `[x, y, z]` (m) derived from the sensor array at construction.
    sensor_positions: Vec<[Length<f64>; 3]>,
    /// Sampling frequency (Hz).
    sampling_frequency: Frequency<f64>,
}

impl From<BeamformerWindowType> for ApodizationType {
    fn from(window: BeamformerWindowType) -> Self {
        match window {
            BeamformerWindowType::Rectangular => Self::Uniform,
            BeamformerWindowType::Hanning => Self::Hanning,
            BeamformerWindowType::Hamming => Self::Hamming,
            BeamformerWindowType::Blackman => Self::Blackman,
        }
    }
}

impl SensorBeamformer {
    /// Construct from a sensor array and typed sampling frequency.
    #[must_use]
    pub fn new(sensor_array: SensorArray, sampling_frequency: Frequency<f64>) -> Self {
        let sensor_positions = sensor_array
            .get_sensor_positions()
            .into_iter()
            .map(|pos| {
                [
                    Length::from_unit::<Meter>(pos.x),
                    Length::from_unit::<Meter>(pos.y),
                    Length::from_unit::<Meter>(pos.z),
                ]
            })
            .collect();

        Self {
            sensor_positions,
            sampling_frequency,
        }
    }

    /// Construct with an additional grid sensor set for volumetric sampling.
    ///
    /// `grid_sensors` is accepted for API symmetry; volumetric-sampling dispatch
    /// remains outside this sensor-beamformer metric contract.
    #[must_use]
    pub fn with_grid_sensors(
        sensor_array: SensorArray,
        _grid_sensors: GridSensorSet,
        sampling_frequency: Frequency<f64>,
    ) -> Self {
        let sensor_positions = sensor_array
            .get_sensor_positions()
            .into_iter()
            .map(|pos| {
                [
                    Length::from_unit::<Meter>(pos.x),
                    Length::from_unit::<Meter>(pos.y),
                    Length::from_unit::<Meter>(pos.z),
                ]
            })
            .collect();

        Self {
            sensor_positions,
            sampling_frequency,
        }
    }

    /// Sensor positions as typed `[x, y, z]` triples in meters.
    #[must_use]
    pub fn positions(&self) -> &[[Length<f64>; 3]] {
        &self.sensor_positions
    }

    /// Compute one-way time-of-flight delays from each sensor to each grid point.
    ///
    /// Returns an `(n_sensors × n_grid_points)` matrix where element `[s, p]` is
    /// the Euclidean distance from sensor `s` to grid point `p` divided by
    /// `sound_speed`.
    ///
    /// Grid points are enumerated in row-major (C) order:
    /// `idx = i*(ny*nz) + j*nz + k`.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn calculate_delays(
        &self,
        image_grid: &Grid,
        sound_speed: Velocity<f64>,
    ) -> KwaversResult<Array2<f64>> {
        let sound_speed = sound_speed.in_unit::<MeterPerSecond>();
        if !sound_speed.is_finite() || sound_speed <= 0.0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "Sound speed must be positive, got {}",
                sound_speed
            )));
        }

        let mut delays = Array2::zeros([self.sensor_positions.len(), image_grid.size()]);
        let x_coords: Vec<f64> = image_grid
            .coordinates(kwavers_grid::GridDimension::X)
            .collect();
        let y_coords: Vec<f64> = image_grid
            .coordinates(kwavers_grid::GridDimension::Y)
            .collect();
        let z_coords: Vec<f64> = image_grid
            .coordinates(kwavers_grid::GridDimension::Z)
            .collect();

        for (sensor_idx, sensor_pos) in self.sensor_positions.iter().enumerate() {
            let sensor_pos = [
                sensor_pos[0].in_unit::<Meter>(),
                sensor_pos[1].in_unit::<Meter>(),
                sensor_pos[2].in_unit::<Meter>(),
            ];
            let mut grid_idx = 0;
            for &x in &x_coords {
                for &y in &y_coords {
                    for &z in &z_coords {
                        let dist = (z - sensor_pos[2])
                            .mul_add(
                                z - sensor_pos[2],
                                (y - sensor_pos[1])
                                    .mul_add(y - sensor_pos[1], (x - sensor_pos[0]).powi(2)),
                            )
                            .sqrt();
                        delays[[sensor_idx, grid_idx]] = dist / sound_speed;
                        grid_idx += 1;
                    }
                }
            }
        }

        Ok(delays)
    }

    /// Apply element-wise apodization window to a delay matrix.
    ///
    /// For each image point column `p`, each sensor row `s` is scaled by the
    /// symmetric window coefficient `w(s)`:
    /// ```text
    /// d'[s, p] = w(s) · d[s, p]
    /// ```
    ///
    /// # Arguments
    /// - `delays` — `(n_sensors × n_image_points)` delay matrix.
    /// - `window_type` — Apodization window to apply.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn apply_windowing(
        &self,
        delays: &Array2<f64>,
        window_type: BeamformerWindowType,
    ) -> KwaversResult<Array2<f64>> {
        let [sensors, points] = delays.shape();
        let mut windowed_delays = delays.clone();
        if points == 0 || sensors <= 1 || window_type == BeamformerWindowType::Rectangular {
            return Ok(windowed_delays);
        }
        let weight = ApodizationType::from(window_type).evaluator(sensors);
        // A contiguous row is a vectorizable multiply with one scalar gain.
        // No coefficient buffer or column-wise walk across cache lines.
        if let Some(data) = windowed_delays.as_slice_mut() {
            for (sensor, row) in data.chunks_exact_mut(points).enumerate() {
                let gain = weight(sensor);
                for sample in row {
                    *sample *= gain;
                }
            }
        } else {
            for sensor in 0..sensors {
                let gain = weight(sensor);
                for point in 0..points {
                    windowed_delays[[sensor, point]] *= gain;
                }
            }
        }
        Ok(windowed_delays)
    }

    /// Compute the complex array manifold (steering) matrix.
    ///
    /// Returns an `(n_sensors × n_angles)` matrix. Column `k` is the array manifold
    /// vector for direction `angles`K` = (θ, φ)`:
    /// ```text
    /// v(θ, φ) = [exp(−j kᵀ p₁), …, exp(−j kᵀ p_N)]ᵀ
    /// ```
    /// where **k** is the wavenumber vector derived from spherical convention:
    /// `(sin θ cos φ, sin θ sin φ, cos θ)`.
    ///
    /// # References
    /// - Van Trees, H. L. (2002): *Optimum Array Processing*, §2.4. Wiley.
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn calculate_steering(
        &self,
        angles: &[(Angle<f64>, Angle<f64>)],
        frequency: Frequency<f64>,
        sound_speed: Velocity<f64>,
    ) -> KwaversResult<Array2<Complex<f64>>> {
        let frequency = frequency.in_unit::<Hertz>();
        let sound_speed = sound_speed.in_unit::<MeterPerSecond>();
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "Frequency must be positive, got {}",
                frequency
            )));
        }
        if !sound_speed.is_finite() || sound_speed <= 0.0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "Sound speed must be positive, got {}",
                sound_speed
            )));
        }

        let n_sensors = self.sensor_positions.len();
        let n_angles = angles.len();
        let mut steering_matrix = Array2::zeros([n_sensors, n_angles]);
        let sensor_positions: Vec<[f64; 3]> = self
            .sensor_positions
            .iter()
            .map(|position| {
                [
                    position[0].in_unit::<Meter>(),
                    position[1].in_unit::<Meter>(),
                    position[2].in_unit::<Meter>(),
                ]
            })
            .collect();

        for (idx, &(theta, phi)) in angles.iter().enumerate() {
            let theta = theta.in_unit::<Radian>();
            let phi = phi.in_unit::<Radian>();
            let sin_theta = theta.sin();
            let direction = [sin_theta * phi.cos(), sin_theta * phi.sin(), theta.cos()];

            let phase_delays = kwavers_math::geometry::delays::plane_wave_phase_delays(
                &sensor_positions,
                direction,
                frequency,
                sound_speed,
            )?;

            for (i, &phase) in phase_delays.iter().enumerate() {
                steering_matrix[[i, idx]] = Complex::new(0.0, phase).exp();
            }
        }

        Ok(steering_matrix)
    }

    /// Derive processing parameters from the current array geometry.
    #[must_use]
    pub fn processing_params(&self) -> SensorProcessingParams {
        SensorProcessingParams {
            n_sensors: self.sensor_positions.len(),
            sampling_frequency: self.sampling_frequency,
            element_spacing: self.calculate_element_spacing(),
            array_aperture: self.calculate_aperture(),
        }
    }

    /// Mean spacing between adjacent elements (m).
    #[must_use]
    fn calculate_element_spacing(&self) -> Length<f64> {
        if self.sensor_positions.len() < 2 {
            return Length::from_base(0.0);
        }

        let mut total = 0.0;
        let mut count = 0usize;

        for i in 0..self.sensor_positions.len() - 1 {
            let pos1 = self.sensor_positions[i];
            let pos2 = self.sensor_positions[i + 1];
            let dx = pos1[0].in_unit::<Meter>() - pos2[0].in_unit::<Meter>();
            let dy = pos1[1].in_unit::<Meter>() - pos2[1].in_unit::<Meter>();
            let dz = pos1[2].in_unit::<Meter>() - pos2[2].in_unit::<Meter>();
            total += dz.mul_add(dz, dy.mul_add(dy, dx.powi(2))).sqrt();
            count += 1;
        }

        if count > 0 {
            Length::from_unit::<Meter>(total / count as f64)
        } else {
            Length::from_base(0.0)
        }
    }

    /// Array aperture = max_x − min_x across all sensor positions (m).
    #[must_use]
    fn calculate_aperture(&self) -> Length<f64> {
        if self.sensor_positions.is_empty() {
            return Length::from_base(0.0);
        }

        let min_x = self
            .sensor_positions
            .iter()
            .fold(f64::INFINITY, |acc, p| acc.min(p[0].in_unit::<Meter>()));
        let max_x = self
            .sensor_positions
            .iter()
            .fold(f64::NEG_INFINITY, |acc, p| acc.max(p[0].in_unit::<Meter>()));

        Length::from_unit::<Meter>(max_x - min_x)
    }
}
