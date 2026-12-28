//! Joule-heating source term from routed tracks, delegating to [`mod@electra_board_field::thermal::joule_source`].

use aequitas_014::systems::si::quantities::{ElectricCurrent, Length};
use electra_ac::conductor::Resistivity;

use crate::geom::GridSpec;
use crate::physics::ampacity::ipc2221::COPPER_RESISTIVITY_OHM_M;

/// Joule-heating source `f = q/k_eff` from routed tracks.
#[must_use]
pub fn joule_source(
    spec: GridSpec,
    board: &crate::board::Board,
    current_a: impl Fn(crate::board::NetId) -> f64,
    copper_oz: f64,
    k_eff: f64,
    thickness: f64,
) -> Vec<f64> {
    electra_board_field::thermal::joule_source(
        spec,
        board,
        |n| ElectricCurrent::from_base(current_a(n)),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
        Length::from_base(thickness),
    )
    .into_iter()
    .map(|q| q.into_base() / k_eff)
    .collect()
}
