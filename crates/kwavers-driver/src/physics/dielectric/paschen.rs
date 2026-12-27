//! Paschen gas-breakdown physics for air, delegating to [`electra_board_field::dielectric`].

use aequitas_014::systems::si::quantities::ElectricPotential;

/// Paschen breakdown voltage (V) for an air gap at pressure-distance product `pd_torr_cm` (Torr·cm).
#[must_use]
pub fn paschen_breakdown_v(pd_torr_cm: f64) -> f64 {
    electra_board_field::dielectric::paschen_breakdown(pd_torr_cm).into_base()
}

/// Minimum air breakdown voltage (≈ 327 V) and the `pd` (Torr·cm) at which it occurs.
#[must_use]
pub fn paschen_min_air() -> (f64, f64) {
    let (v, pd) = electra_board_field::dielectric::paschen_min_air();
    (v.into_base(), pd)
}

/// True if `|voltage_v|` exceeds the Paschen minimum for air.
#[must_use]
pub fn air_breakdown_possible(voltage_v: f64) -> bool {
    electra_board_field::dielectric::air_breakdown_possible(ElectricPotential::from_base(voltage_v))
}
