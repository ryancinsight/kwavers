//! Capacitive drive current & inductive overshoot, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{
    Capacitance, ElectricCurrent, ElectricPotential, Inductance, Time,
};

/// Peak capacitive drive current (A) into load `c_f` over swing `dv` in rise time `risetime_s`.
#[must_use]
pub fn capacitive_drive_current_a(c_f: f64, dv: f64, risetime_s: f64) -> f64 {
    electra_board_field::si_emi::capacitive_drive_current(
        Capacitance::from_base(c_f),
        ElectricPotential::from_base(dv),
        Time::from_base(risetime_s),
    )
    .into_base()
}

/// Inductive overshoot voltage (V): `V = L · dI / dt`.
#[must_use]
pub fn inductive_overshoot_v(inductance_nh: f64, current_a: f64, risetime_s: f64) -> f64 {
    electra_board_field::si_emi::inductive_overshoot(
        Inductance::from_base(inductance_nh * 1.0e-9),
        ElectricCurrent::from_base(current_a),
        Time::from_base(risetime_s),
    )
    .into_base()
}
