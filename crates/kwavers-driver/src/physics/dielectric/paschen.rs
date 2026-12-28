//! Paschen gas-breakdown physics for air, delegating to [`electra_board_field::dielectric`].

use aequitas_014::systems::si::quantities::ElectricPotential;

// One Torr is exactly 1/760 of the standard atmosphere.
fn torr_cm() -> electra_board_field::dielectric::PressureDistance {
    use aequitas_014::systems::si::{
        constants::STANDARD_ATMOSPHERIC_PRESSURE, quantities::Length, units::Centimeter,
    };
    (STANDARD_ATMOSPHERIC_PRESSURE / 760.) * Length::from_unit::<Centimeter>(1.)
}

/// Paschen breakdown voltage (V) for an air gap at pressure-distance product `pd_torr_cm` (Torr·cm).
#[must_use]
pub fn paschen_breakdown_v(pd_torr_cm: f64) -> f64 {
    electra_board_field::dielectric::paschen_breakdown(torr_cm() * pd_torr_cm).into_base()
}

/// Minimum air breakdown voltage (≈ 305 V for the configured air constants) and the `pd` (Torr·cm) at which it occurs.
#[must_use]
pub fn paschen_min_air() -> (f64, f64) {
    let (v, pd) = electra_board_field::dielectric::paschen_min_air();
    (v.into_base(), (pd / torr_cm()).into_base())
}

/// True if `|voltage_v|` exceeds the Paschen minimum for air.
#[must_use]
pub fn air_breakdown_possible(voltage_v: f64) -> bool {
    electra_board_field::dielectric::air_breakdown_possible(ElectricPotential::from_base(voltage_v))
}
