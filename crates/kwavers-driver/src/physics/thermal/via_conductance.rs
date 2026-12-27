//! Thermal-via conductance to the back/inner plane, delegating to [`electra_board_field::thermal`].

use aequitas_014::systems::si::quantities::{Length, ThermalConductivity};

/// Thermal conductance to the back/inner plane (W/K) provided by `n` thermal vias.
#[must_use]
pub fn thermal_via_conductance(
    n: usize,
    drill_m: f64,
    plating_m: f64,
    board_thickness_m: f64,
) -> f64 {
    electra_board_field::thermal::thermal_via_conductance(
        n,
        Length::from_base(drill_m),
        Length::from_base(plating_m),
        Length::from_base(board_thickness_m),
        ThermalConductivity::from_base(400.0),
    )
    .into_base()
}
