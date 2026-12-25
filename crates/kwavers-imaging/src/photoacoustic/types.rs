use super::pressure_series::PressureFieldSeries;
use aequitas::systems::si::{
    quantities::{EnergyPerArea, Frequency, Length, Pressure, Time},
    units::Nanometer,
};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::optical::REFRACTIVE_INDEX_SOFT_TISSUE;
use kwavers_core::constants::{GRUNEISEN_WATER_20C, SOUND_SPEED_WATER_SIM};
use kwavers_medium::properties::OpticalPropertyData;
use leto::{Array2, Array3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WavelengthBand {
    pub wavelength: Length,
}

impl WavelengthBand {
    #[must_use]
    pub fn new(wavelength_nm: f64) -> Self {
        Self {
            wavelength: Length::from_unit::<Nanometer>(wavelength_nm),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhotoacousticResult {
    pub pressure_fields: PressureFieldSeries,
    pub time: Vec<f64>,
    pub reconstructed_image: Array3<f64>,
    pub snr: f64,
}

/// Legacy scalar input adapter. New callers should use `TypedPhotoacousticParameters`.
#[derive(Debug, Clone)]
pub struct PhotoacousticParameters {
    pub wavelengths: Vec<f64>,
    /// Legacy metadata; the spectral phantom owns the actual optical coefficients.
    pub absorption_coefficients: Vec<f64>,
    /// Legacy metadata; not consumed by the spectral phantom.
    pub scattering_coefficients: Vec<f64>,
    /// Legacy metadata; not consumed by the spectral phantom.
    pub anisotropy_factors: Vec<f64>,
    /// One medium coefficient or identical repeats; empty selects water at 20 °C.
    /// Values are not indexed by optical wavelength.
    pub gruneisen_parameters: Vec<f64>,
    pub pulse_duration: f64,
    /// Incident laser pulse fluence in J/m² (1 mJ/cm² = 10 J/m²).
    pub laser_fluence: f64,
    pub speed_of_sound: f64,
    pub center_frequency: f64,
    pub dt: f64,
    pub sensors: Option<usize>,
}

impl Default for PhotoacousticParameters {
    fn default() -> Self {
        Self {
            wavelengths: vec![532.0, 650.0, 750.0, 850.0],
            absorption_coefficients: vec![10.0, 5.0, 2.0, 1.0],
            scattering_coefficients: vec![100.0, 80.0, 60.0, 40.0],
            anisotropy_factors: vec![0.9, 0.85, 0.8, 0.75],
            gruneisen_parameters: vec![GRUNEISEN_WATER_20C],
            pulse_duration: 10e-9,
            laser_fluence: 10.0,
            speed_of_sound: SOUND_SPEED_WATER_SIM,
            center_frequency: 5.0 * MHZ_TO_HZ,
            dt: 1e-9,
            sensors: None,
        }
    }
}

impl PhotoacousticParameters {
    #[must_use]
    pub fn detector_count(&self) -> usize {
        self.sensors.unwrap_or(72)
    }
}

#[derive(Debug)]
pub struct PhotoacousticOpticalProperties;

impl PhotoacousticOpticalProperties {
    fn validate_wavelength(wavelength_nm: f64) -> Result<(), String> {
        if wavelength_nm.is_finite() && wavelength_nm > 0.0 {
            Ok(())
        } else {
            Err(format!(
                "Optical wavelength must be finite and positive, got {wavelength_nm} nm"
            ))
        }
    }

    /// Evaluate the blood optical-property model at `wavelength_nm`.
    ///
    /// # Errors
    ///
    /// Returns an error when the wavelength or resulting coefficients are not
    /// physically valid.
    pub fn blood(wavelength: f64) -> Result<OpticalPropertyData, String> {
        Self::validate_wavelength(wavelength)?;
        // Empirical absorption in cm⁻¹, converted to SI m⁻¹ (×100).
        let absorption_cm = if wavelength < 600.0 {
            (wavelength - 400.0).mul_add(0.5, 100.0)
        } else {
            (wavelength - 600.0).mul_add(-0.1, 50.0)
        };
        let absorption = absorption_cm.max(0.0_f64) * 100.0;

        // Blood scattering in SI m⁻¹ (150 cm⁻¹ = 15_000 m⁻¹).
        OpticalPropertyData::new(absorption, 15_000.0, 0.95, REFRACTIVE_INDEX_SOFT_TISSUE)
    }

    /// Evaluate the soft-tissue optical-property model at `wavelength_nm`.
    ///
    /// # Errors
    ///
    /// Returns an error when the wavelength or resulting coefficients are not
    /// physically valid.
    pub fn soft_tissue(wavelength: f64) -> Result<OpticalPropertyData, String> {
        Self::validate_wavelength(wavelength)?;
        // Convert cm⁻¹ empirical model to SI m⁻¹ (×100); scattering decreases
        // with wavelength as λ^-1.2 (Jacques 2013, Phys. Med. Biol. 58 R37).
        let mu_a = wavelength.mul_add(0.001, 0.1) * 100.0;
        let mu_s = 15_000.0 * (600.0 / wavelength).powf(1.2);
        OpticalPropertyData::new(mu_a, mu_s, 0.8, REFRACTIVE_INDEX_SOFT_TISSUE)
    }

    /// Evaluate the tumor optical-property model at `wavelength_nm`.
    ///
    /// # Errors
    ///
    /// Returns an error when the wavelength or resulting coefficients are not
    /// physically valid.
    pub fn tumor(wavelength: f64) -> Result<OpticalPropertyData, String> {
        Self::validate_wavelength(wavelength)?;
        // Convert cm⁻¹ empirical model to SI m⁻¹ (×100); scattering decreases
        // with wavelength as λ^-1.2 (Jacques 2013).
        let mu_a = wavelength.mul_add(0.01, 5.0) * 100.0;
        let mu_s = 18_000.0 * (600.0 / wavelength).powf(1.2);
        OpticalPropertyData::new(mu_a, mu_s, 0.85, REFRACTIVE_INDEX_SOFT_TISSUE)
    }
}

#[derive(Debug, Clone)]
pub struct InitialPressure {
    pub pressure: Array3<f64>,
    pub max_pressure: f64,
    pub fluence: Array3<f64>,
}

/// Owning, dimensional initial-pressure result. The fluence buffer is moved
/// into this result, so the spectral path does not retain a second copy.
#[derive(Debug, Clone)]
pub struct TypedInitialPressure {
    pub pressure: Pressure<Array3<f64>>,
    pub max_pressure: Pressure,
    pub fluence: EnergyPerArea<Array3<f64>>,
}

impl From<TypedInitialPressure> for InitialPressure {
    fn from(value: TypedInitialPressure) -> Self {
        Self {
            pressure: value.pressure.into_base(),
            max_pressure: value.max_pressure.into_base(),
            fluence: value.fluence.into_base(),
        }
    }
}

impl InitialPressure {
    /// Borrow the initial pressure field without allocating or copying.
    ///
    /// # Examples
    ///
    /// ```compile_fail
    /// use kwavers_imaging::photoacoustic::InitialPressure;
    /// use leto::Array3;
    ///
    /// let initial = InitialPressure {
    ///     pressure: Array3::zeros([1, 1, 1]),
    ///     max_pressure: 0.0,
    ///     fluence: Array3::zeros([1, 1, 1]),
    /// };
    /// let mut pressure = initial.pressure_quantity();
    /// pressure = initial.fluence_quantity();
    /// ```
    #[must_use]
    pub fn pressure_quantity(&self) -> Pressure<&Array3<f64>> {
        Pressure::from_base(&self.pressure)
    }

    /// Borrow the optical pulse fluence without allocating or copying.
    #[must_use]
    pub fn fluence_quantity(&self) -> EnergyPerArea<&Array3<f64>> {
        EnergyPerArea::from_base(&self.fluence)
    }

    /// Maximum initial pressure as a dimensional scalar.
    #[must_use]
    pub fn max_pressure_quantity(&self) -> Pressure {
        Pressure::from_base(self.max_pressure)
    }
}

#[derive(Debug, Clone)]
pub struct PhotoacousticSignalSet {
    pub sensor_positions: Vec<[Length; 3]>,
    pub sensor_data: Pressure<Array2<f64>>,
    pub sampling_frequency: Frequency,
}

#[derive(Debug, Clone)]
pub struct PhotoacousticSimulation {
    pub initial_pressure: TypedInitialPressure,
    pub pressure_fields: PressureFieldSeries,
    pub time_points: Vec<Time>,
    pub signals: PhotoacousticSignalSet,
    pub reconstruction: Array3<f64>,
}

#[derive(Debug, Clone)]
pub struct PhotoacousticValidationReport {
    pub optical_model: String,
    pub wavelength: Length,
    pub stress_confined: bool,
    pub thermal_confined: bool,
    pub total_optical_energy: f64,
    pub max_initial_pressure: Pressure,
    pub relative_pressure_balance_error: f64,
}

#[cfg(test)]
mod tests {
    use super::PhotoacousticOpticalProperties;

    fn assert_invalid_wavelength(wavelength: f64, display: &str) {
        let expected = format!("Optical wavelength must be finite and positive, got {display} nm");
        assert_eq!(
            PhotoacousticOpticalProperties::blood(wavelength),
            Err(expected.clone())
        );
        assert_eq!(
            PhotoacousticOpticalProperties::soft_tissue(wavelength),
            Err(expected.clone())
        );
        assert_eq!(
            PhotoacousticOpticalProperties::tumor(wavelength),
            Err(expected)
        );
    }

    #[test]
    fn wavelength_models_return_validated_aggregates() {
        let blood = PhotoacousticOpticalProperties::blood(750.0).unwrap();
        let tissue = PhotoacousticOpticalProperties::soft_tissue(750.0).unwrap();
        let tumor = PhotoacousticOpticalProperties::tumor(750.0).unwrap();

        assert!(blood.absorption_coefficient() > tissue.absorption_coefficient());
        assert!(tumor.absorption_coefficient() > tissue.absorption_coefficient());
        // SI unit checks (m⁻¹, not cm⁻¹)
        assert!(blood.scattering_coefficient() >= 10_000.0);
        assert!(tissue.scattering_coefficient() >= 10_000.0);
        assert!(tumor.scattering_coefficient() >= 10_000.0);
        assert!(tissue.absorption_coefficient() > 50.0);
        // Scattering decreases with wavelength (Jacques 2013).
        let tissue_532 = PhotoacousticOpticalProperties::soft_tissue(532.0).unwrap();
        let tumor_532 = PhotoacousticOpticalProperties::tumor(532.0).unwrap();
        assert!(tissue.scattering_coefficient() < tissue_532.scattering_coefficient());
        assert!(tumor.scattering_coefficient() < tumor_532.scattering_coefficient());
        assert_eq!(blood.anisotropy(), 0.95);
        assert_eq!(tissue.anisotropy(), 0.8);
        assert_eq!(tumor.anisotropy(), 0.85);
    }

    #[test]
    fn wavelength_models_reject_invalid_inputs() {
        assert_invalid_wavelength(f64::NAN, "NaN");
        assert_invalid_wavelength(f64::INFINITY, "inf");
        assert_invalid_wavelength(0.0, "0");
        assert_invalid_wavelength(-1.0, "-1");
    }
}
