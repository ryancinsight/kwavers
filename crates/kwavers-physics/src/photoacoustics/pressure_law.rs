//! Bulk thermoelastic initial pressure under thermal and stress confinement.

use aequitas::systems::si::quantities::{
    Dimensionless, EnergyPerArea, EnergyPerVolume, Pressure, ReciprocalLength,
};

/// Convert absorbed energy density to initial pressure, p₀ = Γ H.
///
/// This constitutive law assumes confinement and a fixed medium state.
/// Signed Γ is representable; model-specific validity is checked by callers.
#[must_use]
#[inline]
pub fn pressure_from_absorbed_energy(
    gamma: Dimensionless,
    absorbed_energy: EnergyPerVolume,
) -> Pressure {
    gamma * absorbed_energy
}

/// Convert optical pulse fluence to initial pressure, p₀ = Γ μₐ Φ.
///
/// This is a bulk conversion law, not an empirical surface-emitter sensitivity.
#[must_use]
#[inline]
pub fn pressure_from_fluence(
    gamma: Dimensionless,
    absorption: ReciprocalLength,
    fluence: EnergyPerArea,
) -> Pressure {
    gamma * absorption * fluence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_pressure_paths_match_independent_value_oracle() {
        let gamma = Dimensionless::from_base(0.15);
        let absorption = ReciprocalLength::from_base(100.0);
        let fluence = EnergyPerArea::from_base(1000.0);
        let deposition: EnergyPerVolume = absorption * fluence;

        let direct = pressure_from_fluence(gamma, absorption, fluence);
        let deposited = pressure_from_absorbed_energy(gamma, deposition);

        assert!((direct.into_base() - 15_000.0).abs() <= 1e-10);
        assert!((deposited.into_base() - 15_000.0).abs() <= 1e-10);
    }

    #[test]
    fn fixed_medium_gamma_retains_spectral_absorption_and_fluence() {
        let gamma = Dimensionless::from_base(0.22);
        for (mu_a, phi, expected) in [(0.75, 4.0, 0.66), (1.0, 5.0, 1.1)] {
            let pressure = pressure_from_fluence(
                gamma,
                ReciprocalLength::from_base(mu_a),
                EnergyPerArea::from_base(phi),
            );
            assert!((pressure.into_base() - expected).abs() <= 1e-12);
        }
    }
}
