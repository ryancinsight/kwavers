use aequitas_014::systems::si::quantities::Length;
use electra_ac::conductor::Resistivity;

use super::ipc2221::COPPER_RESISTIVITY_OHM_M;

/// DC resistance `R = ρ·l / (w·t)` (Ω) of a copper track of length `len_m`, width `width_m`,
/// and copper weight `copper_oz`.
#[must_use]
pub fn track_resistance(len_m: f64, width_m: f64, copper_oz: f64) -> f64 {
    electra_board_field::ampacity::track_resistance(
        Length::from_base(len_m),
        Length::from_base(width_m),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
    )
    .into_base()
}
