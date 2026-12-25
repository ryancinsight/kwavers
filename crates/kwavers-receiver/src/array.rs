//! Sensor array geometry and configuration
//!
//! This module defines the spatial configuration of sensor arrays.
//! Sensor arrays are hardware concepts (domain layer).
//! Algorithms that use sensor arrays belong in the analysis layer.

use crate::directivity::SensorDirectivity;
use aequitas::systems::si::quantities::{Length, Time, Velocity};
use serde::{Deserialize, Serialize};

/// Position in 3D space (m)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Position {
    /// X coordinate (m)
    pub x: f64,
    /// Y coordinate (m)
    pub y: f64,
    /// Z coordinate (m)
    pub z: f64,
}

impl Position {
    /// Create new position
    #[must_use]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Distance to another position
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
    }

    /// Convert to array
    #[must_use]
    pub fn to_array(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// From array
    #[must_use]
    pub fn from_array(arr: [f64; 3]) -> Self {
        Self::new(arr[0], arr[1], arr[2])
    }

    /// Construct from typed SI [`Length`] coordinates.
    #[must_use]
    pub fn from_lengths(coords: [Length<f64>; 3]) -> Self {
        Self::new(
            coords[0].into_base(),
            coords[1].into_base(),
            coords[2].into_base(),
        )
    }

    /// Return coordinates as typed SI [`Length`] values.
    #[must_use]
    pub fn to_lengths(&self) -> [Length<f64>; 3] {
        [
            Length::from_base(self.x),
            Length::from_base(self.y),
            Length::from_base(self.z),
        ]
    }

    /// Euclidean distance to another position as a typed SI [`Length`].
    #[must_use]
    pub fn distance_length(&self, other: &Self) -> Length<f64> {
        Length::from_base(self.distance_to(other))
    }
}

/// Individual sensor in array
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sensor {
    /// Sensor ID
    pub id: usize,
    /// Position in 3D space (m)
    pub position: Position,
    /// Sensor sensitivity (V/Pa)
    pub sensitivity: f64,
    /// Directivity pattern (0 = omnidirectional)
    pub directivity: f64,
    /// Optional k-Wave-compatible directional response profile.
    #[serde(default)]
    pub directivity_profile: Option<SensorDirectivity>,
}

impl Sensor {
    /// Create new sensor
    #[must_use]
    pub fn new(id: usize, position: Position) -> Self {
        Self {
            id,
            position,
            sensitivity: 1.0,
            directivity: 0.0,
            directivity_profile: None,
        }
    }

    /// Attach a k-Wave-compatible [`SensorDirectivity`] profile.
    #[must_use]
    pub fn with_directivity(mut self, directivity: SensorDirectivity) -> Self {
        self.directivity_profile = Some(directivity);
        self
    }

    /// Set a k-Wave-compatible [`SensorDirectivity`] profile.
    pub fn set_directivity(&mut self, directivity: SensorDirectivity) {
        self.directivity_profile = Some(directivity);
    }

    /// Return the effective [`SensorDirectivity`], falling back to
    /// [`SensorDirectivity::omnidirectional`] when unset.
    #[must_use]
    pub fn effective_directivity(&self) -> SensorDirectivity {
        self.directivity_profile
            .unwrap_or_else(SensorDirectivity::omnidirectional)
    }

    /// Distance to a point
    #[must_use]
    pub fn distance_to(&self, point: &Position) -> f64 {
        self.position.distance_to(point)
    }

    /// Time of flight from a point
    #[must_use]
    pub fn time_of_flight(&self, point: &Position, sound_speed: f64) -> f64 {
        self.distance_to(point) / sound_speed
    }

    /// Time of flight from a point using typed SI [`Velocity`] and [`Time`].
    #[must_use]
    pub fn time_of_flight_typed(&self, point: &Position, sound_speed: Velocity<f64>) -> Time<f64> {
        self.position.distance_length(point) / sound_speed
    }
}

/// Array geometry types
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SensorArrayGeometry {
    /// Linear 1D array
    Linear,
    /// Planar 2D array
    Planar,
    /// Circular/annular array
    Circular,
    /// Spherical array
    Spherical,
    /// Arbitrary geometry
    Arbitrary,
}

/// Sensor array configuration
#[derive(Debug, Clone)]
pub struct SensorArray {
    /// Array sensors
    pub sensors: Vec<Sensor>,
    /// Array geometry
    pub geometry: SensorArrayGeometry,
    /// Reference sound speed (m/s)
    sound_speed: f64,
}

impl SensorArray {
    /// Create new sensor array
    ///
    /// # Arguments
    /// * `sensors` - Vector of sensors (non-empty)
    /// * `sound_speed` - Sound speed in medium (m/s, positive)
    /// * `geometry` - Array geometry type
    ///
    /// # Panics
    /// If sensors is empty or sound_speed <= 0
    #[must_use]
    pub fn new(sensors: Vec<Sensor>, sound_speed: f64, geometry: SensorArrayGeometry) -> Self {
        assert!(!sensors.is_empty(), "Array must have at least one sensor");
        assert!(sound_speed > 0.0, "Sound speed must be positive");

        Self {
            sensors,
            geometry,
            sound_speed,
        }
    }

    /// Create a sensor array using a typed SI [`Velocity`] for sound speed.
    ///
    /// # Panics
    /// If `sensors` is empty or `sound_speed <= 0`.
    #[must_use]
    pub fn new_typed(
        sensors: Vec<Sensor>,
        sound_speed: Velocity<f64>,
        geometry: SensorArrayGeometry,
    ) -> Self {
        Self::new(sensors, sound_speed.into_base(), geometry)
    }

    /// Get sound speed
    #[must_use]
    pub fn sound_speed(&self) -> f64 {
        self.sound_speed
    }

    /// Get sound speed as a typed SI [`Velocity`].
    #[must_use]
    pub fn sound_speed_typed(&self) -> Velocity<f64> {
        Velocity::from_base(self.sound_speed)
    }

    /// Get sensor positions
    #[must_use]
    pub fn get_sensor_positions(&self) -> Vec<Position> {
        self.sensors.iter().map(|s| s.position).collect()
    }

    /// Get position of sensor by index
    #[must_use]
    pub fn get_sensor_position(&self, index: usize) -> Position {
        self.sensors[index].position
    }

    /// Get number of sensors
    #[must_use]
    pub fn num_sensors(&self) -> usize {
        self.sensors.len()
    }

    /// Get sensor by ID
    #[must_use]
    pub fn get_sensor(&self, id: usize) -> Option<&Sensor> {
        self.sensors.iter().find(|s| s.id == id)
    }

    /// Compute array centroid
    #[must_use]
    pub fn centroid(&self) -> Position {
        let n = self.sensors.len() as f64;
        let sum: Position = self
            .sensors
            .iter()
            .fold(Position::new(0.0, 0.0, 0.0), |acc, s| {
                Position::new(
                    acc.x + s.position.x,
                    acc.y + s.position.y,
                    acc.z + s.position.z,
                )
            });
        Position::new(sum.x / n, sum.y / n, sum.z / n)
    }

    /// Set sound speed
    /// # Panics
    /// - Panics if assertion fails: `Sound speed must be positive`.
    ///
    pub fn set_sound_speed(&mut self, sound_speed: f64) {
        assert!(sound_speed > 0.0, "Sound speed must be positive");
        self.sound_speed = sound_speed;
    }

    /// Set sound speed using a typed SI [`Velocity`].
    ///
    /// # Panics
    /// - Panics if `sound_speed <= 0`.
    pub fn set_sound_speed_typed(&mut self, sound_speed: Velocity<f64>) {
        self.set_sound_speed(sound_speed.into_base());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

    #[test]
    fn test_position_distance() {
        let p1 = Position::new(0.0, 0.0, 0.0);
        let p2 = Position::new(3.0, 4.0, 0.0);
        assert!((p1.distance_to(&p2) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_sensor_array_centroid() {
        let sensors = vec![
            Sensor::new(0, Position::new(0.0, 0.0, 0.0)),
            Sensor::new(1, Position::new(2.0, 0.0, 0.0)),
        ];
        let array = SensorArray::new(sensors, SOUND_SPEED_WATER_SIM, SensorArrayGeometry::Linear);
        let centroid = array.centroid();
        assert!((centroid.x - 1.0).abs() < 1e-10);
        assert!((centroid.y - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_time_of_flight() {
        let sensor = Sensor::new(0, Position::new(0.0, 0.0, 0.0));
        let point = Position::new(0.0, 0.0, 1.5);
        let tof = sensor.time_of_flight(&point, SOUND_SPEED_WATER_SIM);
        assert!((tof - 0.001).abs() < 1e-10);
    }

    #[test]
    fn test_typed_sensor_array_and_position_apis() {
        let p = Position::from_lengths([
            Length::from_base(0.0),
            Length::from_base(0.0),
            Length::from_base(1.5),
        ]);
        let sensor = Sensor::new(0, Position::new(0.0, 0.0, 0.0));
        let c = Velocity::from_base(SOUND_SPEED_WATER_SIM);
        let mut array = SensorArray::new_typed(vec![sensor], c, SensorArrayGeometry::Linear);
        assert!((array.sound_speed_typed().into_base() - SOUND_SPEED_WATER_SIM).abs() < 1e-10);
        array.set_sound_speed_typed(Velocity::from_base(1540.0));
        assert!((array.sound_speed() - 1540.0).abs() < 1e-10);
        let tof = array.sensors[0].time_of_flight_typed(&p, c);
        assert!((tof.into_base() - 0.001).abs() < 1e-10);
    }

    #[test]
    fn test_sensor_directivity_profile_fallback_and_override() {
        use aequitas::systems::si::quantities::Angle;
        use aequitas::systems::si::units::Radian;

        let sensor = Sensor::new(0, Position::new(0.0, 0.0, 0.0));
        assert!(sensor.effective_directivity().is_omnidirectional());

        let grad = SensorDirectivity::gradient(Angle::from_unit::<Radian>(0.0)).unwrap();
        let sensor = sensor.with_directivity(grad);
        assert_eq!(sensor.effective_directivity(), grad);
        assert!(!sensor.effective_directivity().is_omnidirectional());

        let mut sensor = sensor;
        let omni = SensorDirectivity::omnidirectional();
        sensor.set_directivity(omni);
        assert!(sensor.effective_directivity().is_omnidirectional());
    }
}
