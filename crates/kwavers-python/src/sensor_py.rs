//! `Sensor` pyclass — acoustic field recorder configuration.

use aequitas::systems::si::quantities::{Angle, Length};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_receiver::{DirectivityPattern, SensorDirectivity};
use leto::Array3;
use numpy::PyReadonlyArray3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Sensor for recording acoustic fields.
///
/// Mathematical Specification:
/// - Point sensor: p(t) at nearest grid voxel to (x₀, y₀, z₀)
/// - Mask sensor: p(t) at multiple positions defined by binary mask
/// - Grid sensor: p(x, y, z, t) on entire grid
/// - Snapping: nearest-voxel rounding (raises `ValueError` if outside grid bounds)
///
/// Equivalent to k-Wave sensor struct.
///
/// # `record_start_index` convention
///
/// Mirrors k-Wave's `sensor.record_start_index` (1-based).  The default `1`
/// records from the first time step.  Setting it to `N` (1 ≤ N ≤ Nt) starts
/// recording at step N and the output has `Nt - N + 1` columns.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct Sensor {
    /// Sensor type
    pub(crate) sensor_type: String,
    /// Position for point sensor
    pub(crate) position: Option<[f64; 3]>,
    /// Binary mask for mask-based sensors
    pub(crate) mask: Option<Array3<bool>>,
    /// k-Wave-style recording mode strings (e.g. `["p", "p_max", "p_rms"]`)
    pub(crate) record_modes: Vec<String>,
    /// k-Wave 1-based start step for recording (default 1 = all steps).
    pub(crate) record_start_index: usize,
    /// Per-sensor directivity angles in radians (k-Wave `sensor.directivity_angle`).
    pub(crate) directivity_angle: Option<Vec<f64>>,
    /// Directivity pattern: `"pressure"` or `"gradient"` (k-Wave `sensor.directivity_pattern`).
    pub(crate) directivity_pattern: Option<String>,
    /// Directivity element size in meters (k-Wave `sensor.directivity_size`).
    pub(crate) directivity_size: Option<f64>,
}

impl Sensor {
    /// Validate and build per-sensor [`SensorDirectivity`] profiles for the solver.
    ///
    /// Returns `Ok(None)` when no directivity fields are configured.
    pub(crate) fn build_directivities(
        &self,
        num_active_sensors: usize,
    ) -> KwaversResult<Option<Vec<SensorDirectivity>>> {
        if self.directivity_angle.is_none()
            && self.directivity_pattern.is_none()
            && self.directivity_size.is_none()
        {
            return Ok(None);
        }

        let Some(ref angles) = self.directivity_angle else {
            return Err(KwaversError::InvalidInput(
                "directivity_angle must be set when directivity_pattern or directivity_size is configured"
                    .to_owned(),
            ));
        };

        if angles.len() != num_active_sensors {
            return Err(KwaversError::InvalidInput(format!(
                "directivity_angle length ({}) must match active sensor count ({num_active_sensors})",
                angles.len()
            )));
        }

        let pattern = match self.directivity_pattern.as_deref() {
            None => DirectivityPattern::Pressure,
            Some(s) => DirectivityPattern::from_kwave_str(s).ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "Invalid directivity_pattern {s:?}; expected 'pressure' or 'gradient'"
                ))
            })?,
        };

        if let Some(size) = self.directivity_size {
            if !size.is_finite() || size <= 0.0 {
                return Err(KwaversError::InvalidInput(format!(
                    "directivity_size must be finite and > 0, got {size}"
                )));
            }
        }

        let mut directivities = Vec::with_capacity(angles.len());
        for (idx, &angle) in angles.iter().enumerate() {
            if !angle.is_finite() {
                return Err(KwaversError::InvalidInput(format!(
                    "directivity_angle[{idx}] must be finite, got {angle}"
                )));
            }
            let profile = match pattern {
                DirectivityPattern::Pressure => {
                    let size = self.directivity_size.ok_or_else(|| {
                        KwaversError::InvalidInput(
                            "directivity_size must be set and > 0 for 'pressure' directivity pattern"
                                .to_owned(),
                        )
                    })?;
                    SensorDirectivity::pressure(Angle::from_base(angle), Length::from_base(size))?
                }
                DirectivityPattern::Gradient => {
                    SensorDirectivity::gradient(Angle::from_base(angle))?
                }
            };
            directivities.push(profile);
        }

        Ok(Some(directivities))
    }
}

#[pymethods]
impl Sensor {
    /// Create a point sensor at specified position.
    ///
    /// Parameters
    /// ----------
    /// position : tuple
    ///     Sensor position [x, y, z] in meters
    ///
    /// Returns
    /// -------
    /// Sensor
    ///     Point sensor
    ///
    /// Examples
    /// --------
    /// >>> sensor = Sensor.point([0.02, 0.02, 0.02])
    #[staticmethod]
    fn point(position: (f64, f64, f64)) -> Self {
        Sensor {
            sensor_type: "point".to_string(),
            position: Some([position.0, position.1, position.2]),
            mask: None,
            record_modes: Vec::new(),
            record_start_index: 1,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        }
    }

    /// Create a mask-based sensor from a binary 3D mask.
    ///
    /// Records pressure at all True positions in the mask.
    /// Equivalent to k-Wave's kSensor(mask).
    ///
    /// Parameters
    /// ----------
    /// mask : ndarray
    ///     3D boolean mask (same shape as grid)
    ///
    /// Returns
    /// -------
    /// Sensor
    ///     Mask-based sensor recording at multiple points
    ///
    /// Examples
    /// --------
    /// >>> mask = np.zeros((32, 32, 32), dtype=bool)
    /// >>> mask[16, 16, 16] = True
    /// >>> sensor = Sensor.from_mask(mask)
    #[staticmethod]
    fn from_mask(mask: PyReadonlyArray3<bool>) -> PyResult<Self> {
        let mask_arr = mask.as_array().to_owned();
        if mask_arr.ndim() != 3 {
            return Err(PyValueError::new_err("Mask must be a 3D array"));
        }
        let num_sensors = mask_arr.iter().filter(|&&v| v).count();
        if num_sensors == 0 {
            return Err(PyValueError::new_err(
                "Sensor mask must have at least one active sensor",
            ));
        }
        Ok(Sensor {
            sensor_type: "mask".to_string(),
            position: None,
            mask: Some(crate::array_utils::owned::into_leto(mask_arr)),
            record_modes: Vec::new(),
            record_start_index: 1,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        })
    }

    /// Create a grid sensor recording entire field.
    ///
    /// Returns
    /// -------
    /// Sensor
    ///     Grid sensor
    ///
    /// Examples
    /// --------
    /// >>> sensor = Sensor.grid()
    #[staticmethod]
    fn grid() -> Self {
        Sensor {
            sensor_type: "grid".to_string(),
            position: None,
            mask: None,
            record_modes: Vec::new(),
            record_start_index: 1,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        }
    }

    /// Set k-Wave-style recording modes.
    ///
    /// Parameters
    /// ----------
    /// modes : list[str]
    ///     Recording mode strings. Supported: `"p"`, `"p_max"`, `"p_min"`, `"p_rms"`, `"p_final"`, `"all"`
    ///
    /// Examples
    /// --------
    /// >>> sensor = Sensor.from_mask(mask)
    /// >>> sensor.set_record(["p", "p_max", "p_rms"])
    #[expect(
        clippy::doc_link_with_quotes,
        reason = "Python docstring example intentionally shows string literals"
    )]
    fn set_record(&mut self, modes: Vec<String>) {
        self.record_modes = modes;
    }

    /// Get current recording modes.
    #[getter]
    fn record(&self) -> Vec<String> {
        self.record_modes.clone()
    }

    /// Set the first time step to record (k-Wave 1-based convention).
    ///
    /// Parameters
    /// ----------
    /// index : int
    ///     First time step at which to start recording (≥ 1).
    ///     Equivalent to k-Wave `sensor.record_start_index`.
    ///     Setting this to `N` yields output with `Nt - N + 1` time samples.
    ///
    /// Examples
    /// --------
    /// >>> # Record only the last 300 time steps of a 1000-step simulation
    /// >>> sensor.set_record_start_index(701)
    fn set_record_start_index(&mut self, index: usize) -> PyResult<()> {
        if index < 1 {
            return Err(PyValueError::new_err(
                "record_start_index must be ≥ 1 (k-Wave 1-based convention)",
            ));
        }
        self.record_start_index = index;
        Ok(())
    }

    /// First time step to record (k-Wave 1-based, default 1).
    #[getter]
    fn record_start_index(&self) -> usize {
        self.record_start_index
    }

    /// Set per-sensor directivity angles in radians (k-Wave `sensor.directivity_angle`).
    ///
    /// Parameters
    /// ----------
    /// angles : list[float]
    ///     Orientation angle of maximum sensitivity (radians, measured from +x)
    ///     for each active sensor point, ordered x-fastest (Fortran order,
    ///     matching k-Wave's `sensor.mask` and `SensorRecorder`).
    fn set_directivity_angle(&mut self, angles: Vec<f64>) -> PyResult<()> {
        if angles.is_empty() {
            return Err(PyValueError::new_err("directivity_angle must not be empty"));
        }
        let expected = self.num_sensors();
        if expected > 0 && angles.len() != expected {
            return Err(PyValueError::new_err(format!(
                "directivity_angle length ({}) must match num_sensors ({expected})",
                angles.len()
            )));
        }
        for (idx, &angle) in angles.iter().enumerate() {
            if !angle.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "directivity_angle[{idx}] must be finite, got {angle}"
                )));
            }
        }
        self.directivity_angle = Some(angles);
        Ok(())
    }

    /// Per-sensor directivity angles in radians, or `None` if unset.
    #[getter]
    fn directivity_angle(&self) -> Option<Vec<f64>> {
        self.directivity_angle.clone()
    }

    /// Set sensor directivity pattern (k-Wave `sensor.directivity_pattern`).
    ///
    /// Parameters
    /// ----------
    /// pattern : str
    ///     `"pressure"` (finite-aperture sinc response) or `"gradient"` (dipole cos response).
    fn set_directivity_pattern(&mut self, pattern: String) -> PyResult<()> {
        let Some(parsed) = DirectivityPattern::from_kwave_str(&pattern) else {
            return Err(PyValueError::new_err(format!(
                "Invalid directivity_pattern {pattern:?}; expected 'pressure' or 'gradient'"
            )));
        };
        self.directivity_pattern = Some(parsed.as_kwave_str().to_owned());
        Ok(())
    }

    /// Sensor directivity pattern (`"pressure"` or `"gradient"`), or `None` if unset.
    #[getter]
    fn directivity_pattern(&self) -> Option<String> {
        self.directivity_pattern.clone()
    }

    /// Set sensor directivity element size in meters (k-Wave `sensor.directivity_size`).
    ///
    /// Parameters
    /// ----------
    /// size : float
    ///     Equivalent element width/diameter in meters (must be finite and > 0).
    fn set_directivity_size(&mut self, size: f64) -> PyResult<()> {
        if !size.is_finite() || size <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "directivity_size must be finite and > 0, got {size}"
            )));
        }
        self.directivity_size = Some(size);
        Ok(())
    }

    /// Sensor directivity element size in meters, or `None` if unset.
    #[getter]
    fn directivity_size(&self) -> Option<f64> {
        self.directivity_size
    }

    /// Number of active sensor points.
    #[getter]
    fn num_sensors(&self) -> usize {
        match &self.mask {
            Some(m) => m.iter().filter(|&&v| v).count(),
            None if self.sensor_type == "point" => 1,
            _ => 0,
        }
    }

    /// Sensor type.
    #[getter]
    fn sensor_type(&self) -> &str {
        &self.sensor_type
    }

    /// String representation.
    fn __repr__(&self) -> String {
        match &self.sensor_type {
            t if t == "point" => {
                let pos = self.position.unwrap_or([0.0, 0.0, 0.0]);
                format!(
                    "Sensor.point(position=[{:.3e}, {:.3e}, {:.3e}])",
                    pos[0], pos[1], pos[2]
                )
            }
            t if t == "mask" => {
                let n = self
                    .mask
                    .as_ref()
                    .map_or(0, |m| m.iter().filter(|&&v| v).count());
                format!("Sensor.from_mask(num_sensors={})", n)
            }
            _ => "Sensor.grid()".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_sensor(n: usize) -> Sensor {
        let mut mask = Array3::from_elem((n, 1, 1), false);
        for i in 0..n {
            mask[[i, 0, 0]] = true;
        }
        Sensor {
            sensor_type: "mask".to_string(),
            position: None,
            mask: Some(mask),
            record_modes: Vec::new(),
            record_start_index: 1,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        }
    }

    #[test]
    fn build_directivities_returns_none_when_unset() {
        let sensor = Sensor::point((0.0, 0.0, 0.0));
        assert!(sensor.build_directivities(1).unwrap().is_none());
    }

    #[test]
    fn build_directivities_pressure_and_gradient_round_trip() {
        let mut pressure = mask_sensor(2);
        pressure.set_directivity_angle(vec![0.0, 0.5]).unwrap();
        pressure
            .set_directivity_pattern("pressure".to_string())
            .unwrap();
        pressure.set_directivity_size(2e-3).unwrap();
        let built = pressure.build_directivities(2).unwrap().unwrap();
        assert_eq!(built.len(), 2);
        assert_eq!(built[0].pattern(), DirectivityPattern::Pressure);
        assert!((built[1].angle_rad() - 0.5).abs() < 1e-12);
        assert!((built[0].size_m() - 2e-3).abs() < 1e-12);

        let mut gradient = mask_sensor(2);
        gradient
            .set_directivity_angle(vec![0.0, std::f64::consts::FRAC_PI_2])
            .unwrap();
        gradient
            .set_directivity_pattern("GRADIENT".to_string())
            .unwrap();
        let built = gradient.build_directivities(2).unwrap().unwrap();
        assert_eq!(built.len(), 2);
        assert_eq!(built[0].pattern(), DirectivityPattern::Gradient);
    }

    #[test]
    fn build_directivities_rejects_invalid_configurations() {
        let mut no_angle = mask_sensor(1);
        no_angle.directivity_size = Some(1e-3);
        assert!(no_angle.build_directivities(1).is_err());

        let mut pressure_no_size = mask_sensor(1);
        pressure_no_size.directivity_angle = Some(vec![0.0]);
        assert!(pressure_no_size.build_directivities(1).is_err());

        let mut bad_len = mask_sensor(2);
        bad_len.directivity_angle = Some(vec![0.0]);
        bad_len.directivity_size = Some(1e-3);
        assert!(bad_len.build_directivities(2).is_err());

        let mut bad_angle = mask_sensor(1);
        bad_angle.directivity_angle = Some(vec![f64::NAN]);
        bad_angle.directivity_size = Some(1e-3);
        assert!(bad_angle.build_directivities(1).is_err());

        let mut bad_size = mask_sensor(1);
        bad_size.directivity_angle = Some(vec![0.0]);
        bad_size.directivity_size = Some(0.0);
        assert!(bad_size.build_directivities(1).is_err());

        let mut neg_size = mask_sensor(1);
        neg_size.directivity_angle = Some(vec![0.0]);
        neg_size.directivity_size = Some(-1e-3);
        assert!(neg_size.build_directivities(1).is_err());

        let mut bad_pattern = mask_sensor(1);
        bad_pattern.directivity_angle = Some(vec![0.0]);
        bad_pattern.directivity_pattern = Some("cardioid".to_string());
        bad_pattern.directivity_size = Some(1e-3);
        assert!(bad_pattern.build_directivities(1).is_err());
    }

    #[test]
    fn py_setters_validate_inputs() {
        let mut sensor = mask_sensor(2);
        assert!(sensor.set_directivity_angle(vec![]).is_err());
        assert!(sensor.set_directivity_angle(vec![0.0]).is_err());
        assert!(sensor
            .set_directivity_angle(vec![0.0, f64::INFINITY])
            .is_err());
        assert!(sensor
            .set_directivity_pattern("invalid".to_string())
            .is_err());
        assert!(sensor.set_directivity_size(0.0).is_err());
        assert!(sensor.set_directivity_size(-1e-4).is_err());
        assert!(sensor.set_directivity_size(f64::NAN).is_err());

        let mut grid_sensor = Sensor::grid();
        assert!(grid_sensor.set_directivity_angle(vec![0.0, 0.5]).is_ok());
        assert!(grid_sensor.set_directivity_angle(vec![]).is_err());
    }
}
