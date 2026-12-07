use super::{GrueneisenModel, ThermoelasticReport};
use aequitas::systems::si::{
    quantities::{
        EnergyPerArea, EnergyPerVolume, ReciprocalLength, ThermodynamicTemperature, Time,
    },
    units::DegreeCelsius,
};
use kwavers_core::error::KwaversResult;
use kwavers_imaging::photoacoustic::ThermoelasticProperties;

#[derive(Debug)]
pub struct PhotoacousticGoverningEquations;

impl PhotoacousticGoverningEquations {
    #[must_use]
    pub fn absorbed_energy_density(mu_a_m_inv: f64, fluence_j_m2: f64) -> f64 {
        Self::absorbed_energy_density_typed(
            ReciprocalLength::from_base(mu_a_m_inv),
            EnergyPerArea::from_base(fluence_j_m2),
        )
        .into_base()
    }

    /// Compute pulse-integrated energy deposition per unit volume.
    #[must_use]
    pub fn absorbed_energy_density_typed(
        absorption: ReciprocalLength,
        fluence: EnergyPerArea,
    ) -> EnergyPerVolume {
        absorption * fluence
    }

    /// Compute initial pressure using a [`GrueneisenModel`] at the given temperature.
    ///
    /// ## Formula
    ///
    /// ```text
    /// p₀ = Γ(T) · μ_a · Φ
    /// ```
    ///
    /// Callers that only have a bare `f64` Grüneisen coefficient should construct
    /// `GrueneisenModel::constant(gamma)` and pass body temperature (37.0 °C).
    /// # Errors
    /// - Propagates invalid confinement-domain parameters.
    pub fn initial_pressure(
        mu_a_m_inv: f64,
        fluence_j_m2: f64,
        pulse_duration_s: f64,
        thermoelastic: ThermoelasticProperties,
        gruneisen: &GrueneisenModel,
        temperature_celsius: f64,
    ) -> KwaversResult<ThermoelasticReport> {
        Self::initial_pressure_typed(
            ReciprocalLength::from_base(mu_a_m_inv),
            EnergyPerArea::from_base(fluence_j_m2),
            Time::from_base(pulse_duration_s),
            thermoelastic,
            gruneisen,
            ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(temperature_celsius),
        )
    }

    /// Compute initial pressure from typed spectral absorption and pulse fluence.
    ///
    /// # Errors
    /// Propagates invalid confinement-domain parameters.
    pub fn initial_pressure_typed(
        absorption: ReciprocalLength,
        fluence: EnergyPerArea,
        pulse_duration: Time,
        thermoelastic: ThermoelasticProperties,
        gruneisen: &GrueneisenModel,
        temperature: ThermodynamicTemperature,
    ) -> KwaversResult<ThermoelasticReport> {
        ThermoelasticReport::from_typed_absorbed_energy(
            Self::absorbed_energy_density_typed(absorption, fluence),
            absorption,
            pulse_duration,
            thermoelastic,
            gruneisen,
            temperature,
        )
    }
}
