use aequitas_014::systems::si::quantities::{Frequency, Length};
use electra_ac::conductor::Resistivity;

use super::ipc2221::COPPER_RESISTIVITY_OHM_M;

/// Electromagnetic skin depth in copper (m): `δ = √(ρ / (π·f·μ₀))`.
#[must_use]
pub fn skin_depth_m(freq_hz: f64) -> f64 {
    electra_board_field::ampacity::skin_depth(
        Frequency::from_base(freq_hz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
    )
    .into_base()
}

/// AC / DC resistance ratio `R_ac / R_dc` for a foil of `thickness_m` at `freq_hz`.
#[must_use]
pub fn ac_resistance_factor(thickness_m: f64, freq_hz: f64) -> f64 {
    electra_board_field::ampacity::foil_ac_resistance_factor(
        Length::from_base(thickness_m),
        Frequency::from_base(freq_hz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
    )
    .into_base()
}
