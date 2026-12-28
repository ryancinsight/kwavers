//! First-order radiated-EMI estimate, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{Area, ElectricCurrent, Frequency, Length};

/// First-order radiated EMI estimate (dBµV/m) at test distance `r_m`.
#[must_use]
pub fn radiated_emi_dbuv_m(f_hz: f64, loop_area_mm2: f64, i_pk_a: f64, r_m: f64) -> f64 {
    electra_board_field::si_emi::radiated_emi(
        Frequency::from_base(f_hz),
        Area::from_base(loop_area_mm2 * 1.0e-6),
        ElectricCurrent::from_base(i_pk_a),
        Length::from_base(r_m),
    )
    .square_law_power()
    .in_unit::<aequitas_014::systems::si::levels::Decibel>()
}
