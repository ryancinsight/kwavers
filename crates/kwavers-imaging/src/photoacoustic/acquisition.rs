//! Canonical acquisition quantities for the spectral photoacoustic simulator.

use aequitas::systems::si::{
    quantities::{Dimensionless, EnergyPerArea, Frequency, Length, Time, Velocity},
    units::Nanometer,
};
use hyperion::quantity::EnergyFluence;
use kwavers_core::constants::thermodynamic::GRUNEISEN_WATER_20C;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_core::validation::validate_positive_finite;

use super::PhotoacousticParameters;

/// One medium state and a sequence of optical excitation wavelengths.
///
/// Optical coefficients belong to the optical property provider, not this
/// acquisition configuration. Pulse duration, frequency and time step are
/// retained acquisition metadata; the current phantom propagation path uses
/// its own stable time discretization.
/// Canonical acquisition quantities for the spectral photoacoustic simulator.
///
/// # Examples
///
/// ```compile_fail
/// use kwavers_imaging::photoacoustic::{
///     PhotoacousticParameters, TypedPhotoacousticParameters, WavelengthBand,
/// };
///
/// let mut parameters =
///     TypedPhotoacousticParameters::try_from(PhotoacousticParameters::default()).unwrap();
/// parameters.center_frequency = WavelengthBand::new(650.0).wavelength;
/// ```
#[derive(Debug, Clone)]
pub struct TypedPhotoacousticParameters {
    pub wavelengths: Vec<Length>,
    pub gruneisen: Dimensionless,
    pub pulse_duration: Time,
    pub laser_fluence: EnergyFluence<f64>,
    pub speed_of_sound: Velocity,
    pub center_frequency: Frequency,
    pub dt: Time,
    pub sensors: Option<usize>,
}

impl TypedPhotoacousticParameters {
    /// Validate acquisition inputs before allocating a simulation.
    ///
    /// # Errors
    /// Rejects invalid wavelengths, medium coefficients and acquisition scales.
    pub fn validate(&self) -> KwaversResult<()> {
        resolve_medium_gruneisen(&[self.gruneisen.into_base()])?;
        for wavelength in &self.wavelengths {
            validate_positive_finite(
                "wavelength",
                wavelength.into_base(),
                "must be finite and positive",
            )?;
        }
        for (name, value) in [
            ("pulse_duration", self.pulse_duration.into_base()),
            ("speed_of_sound", self.speed_of_sound.into_base()),
            ("center_frequency", self.center_frequency.into_base()),
            ("dt", self.dt.into_base()),
        ] {
            validate_positive_finite(name, value, "must be finite and positive")?;
        }
        Ok(())
    }

    /// Requested detector count, using the legacy default.
    #[must_use]
    pub fn detector_count(&self) -> usize {
        self.sensors.unwrap_or(72)
    }
}

impl TryFrom<PhotoacousticParameters> for TypedPhotoacousticParameters {
    type Error = KwaversError;

    /// Translate legacy SI/nanometre inputs once. Legacy optical vectors are
    /// not applied: the simulator has always used spectral phantom maps.
    fn try_from(value: PhotoacousticParameters) -> KwaversResult<Self> {
        let parameters = Self {
            wavelengths: value
                .wavelengths
                .into_iter()
                .map(Length::from_unit::<Nanometer>)
                .collect(),
            gruneisen: resolve_medium_gruneisen(&value.gruneisen_parameters)?,
            pulse_duration: Time::from_base(value.pulse_duration),
            laser_fluence: EnergyFluence::new(EnergyPerArea::from_base(value.laser_fluence))
                .map_err(|error| KwaversError::InvalidInput(error.to_string()))?,
            speed_of_sound: Velocity::from_base(value.speed_of_sound),
            center_frequency: Frequency::from_base(value.center_frequency),
            dt: Time::from_base(value.dt),
            sensors: value.sensors,
        };
        parameters.validate()?;
        Ok(parameters)
    }
}

/// Resolve the legacy coefficient vector to one medium property.
///
/// # Errors
/// Rejects mixed, negative or nonfinite coefficients. An empty vector retains
/// the water-at-20-degrees-C reference behavior.
pub fn resolve_medium_gruneisen(values: &[f64]) -> KwaversResult<Dimensionless> {
    let gamma = values.first().copied().unwrap_or(GRUNEISEN_WATER_20C);
    if !gamma.is_finite() || gamma < 0.0 || values.iter().any(|&value| value != gamma) {
        return Err(ValidationError::InvalidParameter {
            parameter: "gruneisen_parameters".into(),
            reason: "expected one finite nonnegative medium coefficient or identical repeats"
                .into(),
        }
        .into());
    }
    Ok(Dimensionless::from_base(gamma))
}
