//! Thermal and mass transfer rate calculations for IMEX implicit step
//!
//! ## Mathematical Foundation
//!
//! ### Thermal rate (dT/dt)
//! Compression heating: -(γ-1) T v / R
//! Heat transfer: -h (T - T_ambient) / (n_gas + n_vapor)
//! Nusselt correlation: Nu = 2 + 0.6 Pe^(1/3)
//!
//! ### Mass transfer rate (dn_vapor/dt)
//! Antoine equation for equilibrium vapor pressure
//! Sherwood correlation for mass transfer coefficient

use super::integrator::BubbleIMEXIntegrator;
use crate::acoustics::bubble_dynamics::BubbleState;
use kwavers_core::constants::thermodynamic::{
    NUSSELT_CONSTANT, NUSSELT_PECLET_COEFF, SHERWOOD_PECLET_EXPONENT, T_AMBIENT,
    VAPOR_DIFFUSION_COEFFICIENT,
};
use kwavers_core::error::KwaversResult;

impl BubbleIMEXIntegrator {
    /// Calculate thermal and mass transfer rates without modifying state
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(crate) fn calculate_thermal_mass_transfer_rates(
        &self,
        state: &BubbleState,
    ) -> KwaversResult<(f64, f64)> {
        let r = state.radius;
        let v = state.wall_velocity;
        let temperature = state.temperature;
        let n_vapor = state.n_vapor;
        let n_gas = state.n_gas;

        let params = self.solver.params();
        let thermal_diffusivity =
            params.thermal_conductivity / (params.rho_liquid * params.specific_heat_liquid);
        let peclet = (2.0 * r * v.abs()) / thermal_diffusivity;
        let k_b = *aequitas::systems::si::constants::BOLTZMANN_CONSTANT.as_base();
        let area = state.surface_area();
        let dt_dt = if params.use_thermal_effects {
            let gamma = self.calculate_effective_polytropic_index(state);

            let nusselt = NUSSELT_PECLET_COEFF.mul_add(peclet.sqrt(), NUSSELT_CONSTANT);
            let h = nusselt * params.thermal_conductivity / (2.0 * r);

            // Adiabatic compression heating: dT/dt = -3(γ-1)·T·Ṙ/R (Brennen 1995 §2.22).
            let compression_heating = -3.0 * (gamma - 1.0) * temperature * v / r;
            // Conduction cooling rate using total molecule count N and c_v ≈ 2.5·k_B.
            let heat_capacity = (n_gas + n_vapor) * 2.5 * k_b;
            let heat_transfer = if heat_capacity > 0.0 {
                -h * area * (temperature - T_AMBIENT) / heat_capacity
            } else {
                0.0
            };

            compression_heating + heat_transfer
        } else {
            0.0
        };

        let dn_vapor_dt = if params.use_mass_transfer {
            let p_vapor_eq = Self::calculate_equilibrium_vapor_pressure(temperature);
            // Ideal-gas vapor pressure for molecule count n_vapor: p_v = n_vapor·k_B·T / V.
            let p_vapor_actual = n_vapor * k_b * temperature / state.volume();

            let d_vapor = VAPOR_DIFFUSION_COEFFICIENT;
            let sherwood = NUSSELT_PECLET_COEFF
                .mul_add(peclet.powf(SHERWOOD_PECLET_EXPONENT), NUSSELT_CONSTANT);
            let k_mass = sherwood * d_vapor / (2.0 * r);

            let driving_force = p_vapor_eq - p_vapor_actual;
            // Return molecular rate [molecules/s] matching BubbleState.n_vapor.
            k_mass * driving_force * area / (k_b * temperature)
        } else {
            0.0
        };

        Ok((dt_dt, dn_vapor_dt))
    }

    /// Calculate effective polytropic index for thermal model
    pub(crate) fn calculate_effective_polytropic_index(&self, state: &BubbleState) -> f64 {
        use kwavers_core::constants::cavitation::{MIN_PECLET_NUMBER, PECLET_SCALING_FACTOR};

        let params = self.solver.params();
        let thermal_diffusivity =
            params.thermal_conductivity / (params.rho_liquid * params.specific_heat_liquid);
        let peclet = (2.0 * state.radius * state.wall_velocity.abs()) / thermal_diffusivity;
        let peclet_eff = peclet.max(MIN_PECLET_NUMBER);

        let gamma_gas = state.gas_species.gamma();
        1.0 + (gamma_gas - 1.0) / (1.0 + PECLET_SCALING_FACTOR / peclet_eff)
    }

    /// Calculate equilibrium vapor pressure at given temperature (Antoine equation).
    ///
    /// log₁₀(P_mmHg) = A − B / (C + T_celsius); coefficients from Stull (1947).
    pub(crate) fn calculate_equilibrium_vapor_pressure(temperature: f64) -> f64 {
        let t_celsius = kwavers_core::constants::thermodynamic::kelvin_to_celsius(temperature);
        kwavers_core::constants::thermodynamic::water_antoine_pressure_pa(t_celsius)
    }
}

#[cfg(test)]
mod pressure_tests {
    #[test]
    fn antoine_at_body_temperature_uses_conventional_mercury() {
        let actual = super::BubbleIMEXIntegrator::calculate_equilibrium_vapor_pressure(310.15);
        assert!((actual - 6_259.931_149_509_713).abs() < 1e-8);
    }
}
