//! Planar commutation-loop inductance, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::Area;

/// First-order partial-inductance estimate (nH) for a planar loop of area `a_mm2`.
#[must_use]
pub fn loop_inductance_nh(a_mm2: f64) -> f64 {
    electra_board_field::si_emi::loop_inductance(Area::from_base(a_mm2 * 1.0e-6)).into_base()
        * 1.0e9
}
