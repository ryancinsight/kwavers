use aequitas::systems::si::{
    quantities::{Length, Pressure, SurfaceTension, ThermodynamicTemperature},
    units::DegreeCelsius,
};

use super::StateDependentConstants;
use crate::constants::cavitation::blake_rarefaction_amplitude;
use crate::constants::thermodynamic::KELVIN_OFFSET_C;

impl StateDependentConstants {
    /// Calculate surface tension of water with temperature dependence
    ///
    /// Uses International Association for the Properties of Water and Steam (IAPWS)
    /// correlation with critical point scaling:
    /// σ(T) = B·τ^μ·(1 + b·τ)
    ///
    /// Where τ = 1 - T/T_c (reduced temperature)
    /// Constants: B = 0.2358 N/m, μ = 1.256, b = -0.625
    ///
    /// Valid range: 0-370°C
    ///
    /// # Arguments
    /// * `temperature` - Temperature [°C]
    ///
    /// # Returns
    /// Surface tension [N/m]
    #[must_use]
    pub fn surface_tension_water(&self, temperature: f64) -> f64 {
        const T_CRITICAL: f64 = 647.096; // K (IAPWS critical temperature)
        const B: f64 = 0.2358; // N/m (amplitude)
        const MU: f64 = 1.256; // Exponent
        const BETA: f64 = -0.625; // Correction coefficient

        let t_kelvin = temperature + KELVIN_OFFSET_C;

        if t_kelvin >= T_CRITICAL {
            return 0.0;
        }

        let tau = 1.0 - t_kelvin / T_CRITICAL;
        let sigma = B * tau.powf(MU) * BETA.mul_add(tau, 1.0);

        sigma.max(0.0)
    }

    /// Calculate vapor pressure of water with temperature dependence
    ///
    /// Uses Antoine equation:
    /// log₁₀(P_v) = A - B/(C + T)
    ///
    /// Where P_v is in mmHg and T in °C.
    ///
    /// Constants for water (0-100°C):
    /// - A = 8.07131
    /// - B = 1730.63
    /// - C = 233.426
    ///
    /// # Arguments
    /// * `temperature` - Temperature [°C]
    ///
    /// # Returns
    /// Vapor pressure (Pa)
    #[must_use]
    pub fn vapor_pressure_water(&self, temperature: f64) -> f64 {
        crate::constants::thermodynamic::water_antoine_pressure_pa(temperature)
    }

    /// Signed acoustic-pressure excursion (Pa) at the static Blake limit.
    ///
    /// Accepts temperature in °C, nucleus radius in m, and ambient absolute
    /// pressure in Pa. Returns negative infinity when no finite threshold is
    /// available. Use [Self::cavitation_threshold_typed] for typed inputs.
    #[must_use]
    pub fn cavitation_threshold(
        &self,
        temperature: f64,
        nuclei_radius: f64,
        ambient_pressure: f64,
    ) -> f64 {
        self.cavitation_threshold_typed(
            ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(temperature),
            Length::from_base(nuclei_radius),
            Pressure::from_base(ambient_pressure),
        )
        .into_base()
    }

    /// Signed acoustic-pressure excursion relative to ambient pressure, not
    /// absolute liquid pressure. This equilibrium criterion does not model
    /// dynamic inception under a finite-duration pulse.
    #[must_use]
    pub fn cavitation_threshold_typed(
        &self,
        temperature: ThermodynamicTemperature,
        radius: Length,
        ambient: Pressure,
    ) -> Pressure {
        let celsius = temperature.in_affine_unit::<DegreeCelsius>();
        if !(0.0..=100.0).contains(&celsius) {
            return Pressure::from_base(f64::NEG_INFINITY);
        }
        let vapor = Pressure::from_base(self.vapor_pressure_water(celsius));
        let surface = SurfaceTension::from_base(self.surface_tension_water(celsius));
        -blake_rarefaction_amplitude(surface, radius, ambient, vapor)
    }
}

#[cfg(test)]
mod pressure_tests {
    #[test]
    fn antoine_at_body_temperature_uses_conventional_mercury() {
        let actual = super::StateDependentConstants::default().vapor_pressure_water(37.0);
        assert!((actual - 6_259.931_149_509_713).abs() < 1e-8);
    }
}
