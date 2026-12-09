use aequitas::systems::si::{
    quantities::{Pressure, ThermodynamicTemperature, Velocity},
    units::DegreeCelsius,
};

use super::StateDependentConstants;
use crate::constants::fundamental::ACOUSTIC_ABSORPTION_TISSUE;
use crate::constants::numerical::MHZ_TO_HZ;
use crate::constants::thermodynamic::BODY_TEMPERATURE_C;
use crate::constants::tissue_acoustics::SOFT_TISSUE_ABSORPTION_POWER_Y;
use crate::constants::water::{if97_liquid_sound_speed, WaterProperties};

impl StateDependentConstants {
    /// Speed of sound (m/s) in pure liquid water at °C and absolute Pa.
    /// IAPWS IF97 Region 1; returns NaN outside the liquid model's domain.
    #[must_use]
    pub fn sound_speed_water(&self, temperature: f64, pressure: f64) -> f64 {
        self.sound_speed_water_typed(
            ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(temperature),
            Pressure::from_base(pressure),
        )
        .map_or(f64::NAN, Velocity::into_base)
    }

    /// Typed speed of sound in the supported pure-liquid IF97 domain.
    #[must_use]
    pub fn sound_speed_water_typed(
        &self,
        temperature: ThermodynamicTemperature,
        pressure: Pressure,
    ) -> Option<Velocity> {
        if97_liquid_sound_speed(temperature, pressure)
    }

    /// Calculate nonlinear parameter B/A for water with temperature dependence
    ///
    /// Delegates to [`WaterProperties::nonlinear_parameter`] which uses the
    /// Beyer (1960) 4th-order polynomial fit. Valid range: 0-100°C
    ///
    /// # Arguments
    /// * `temperature` - Temperature [°C]
    ///
    /// # Returns
    /// Nonlinear parameter B/A (dimensionless)
    #[must_use]
    pub fn nonlinear_parameter_water(&self, temperature: f64) -> f64 {
        WaterProperties::nonlinear_parameter(temperature)
    }

    /// Calculate frequency-dependent attenuation coefficient for water
    ///
    /// Uses power law model: α(f) = α₀·f^b with Francois & Garrison (1982) model.
    ///
    /// # Arguments
    /// * `frequency` - Frequency (Hz)
    /// * `temperature` - Temperature [°C]
    ///
    /// # Returns
    /// Attenuation coefficient [Np/m]
    #[must_use]
    pub fn attenuation_coefficient_water(&self, frequency: f64, temperature: f64) -> f64 {
        WaterProperties::absorption_coefficient(
            frequency,
            temperature,
            0.0, // depth
            0.0, // salinity (fresh water)
            7.0, // pH (neutral)
        )
    }

    /// Calculate frequency-dependent attenuation coefficient for soft tissue
    ///
    /// Power law model: α(f) = α₀·f^y
    ///
    /// For generic soft tissue (Duck 1990):
    /// - α₀ = 0.5 dB/(cm·MHz^y) — the power-law prefactor, numerically the
    ///   attenuation at 1 MHz; its units carry the exponent, so with
    ///   y = 1.1 they are dB/(cm·MHz^1.1), not dB/(cm·MHz)
    /// - y = 1.1 ([`SOFT_TISSUE_ABSORPTION_POWER_Y`], the crate-wide
    ///   soft-tissue absorption power)
    ///
    /// Temperature dependence (Q10 = 1.3):
    /// α(T) = α(T₀)·Q10^((T - T₀)/10)
    ///
    /// # Arguments
    /// * `frequency` - Frequency (Hz)
    /// * `temperature` - Temperature [°C]
    ///
    /// # Returns
    /// Attenuation coefficient [Np/m]
    #[must_use]
    pub fn attenuation_coefficient_tissue(&self, frequency: f64, temperature: f64) -> f64 {
        let alpha_0 = ACOUSTIC_ABSORPTION_TISSUE; // dB/(cm·MHz^y)
        let t_ref = BODY_TEMPERATURE_C; // Body temperature reference [°C]
        const Q10: f64 = 1.3; // Temperature sensitivity

        let f_mhz = frequency / MHZ_TO_HZ;
        let alpha_db_cm = alpha_0 * f_mhz.powf(SOFT_TISSUE_ABSORPTION_POWER_Y);
        let temp_factor = Q10.powf((temperature - t_ref) / 10.0);
        let alpha_db_cm_corrected = alpha_db_cm * temp_factor;

        alpha_db_cm_corrected * crate::constants::DB_TO_NP * 100.0
    }

    /// Calculate acoustic impedance Z = ρ·c
    ///
    /// # Arguments
    /// * `temperature` - Temperature [°C]
    /// * `pressure` - Absolute pressure (Pa)
    ///
    /// # Returns
    /// Acoustic impedance [kg/(m²·s)] or (Rayl)
    #[must_use]
    pub fn acoustic_impedance_water(&self, temperature: f64, pressure: f64) -> f64 {
        let rho = WaterProperties::density(temperature);
        let c = self.sound_speed_water(temperature, pressure);
        rho * c
    }

    /// Calculate bulk modulus K = ρ·c²
    ///
    /// # Arguments
    /// * `temperature` - Temperature [°C]
    /// * `pressure` - Absolute pressure (Pa)
    ///
    /// # Returns
    /// Bulk modulus (Pa)
    #[must_use]
    pub fn bulk_modulus_water(&self, temperature: f64, pressure: f64) -> f64 {
        let rho = WaterProperties::density(temperature);
        let c = self.sound_speed_water(temperature, pressure);
        rho * c * c
    }
}
