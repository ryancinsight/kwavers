//! PDN target-impedance sizing kernel, delegating to [`electra_board_field::pdn_budget`].

use aequitas_014::systems::si::quantities::{
    Capacitance, ElectricCurrent, ElectricPotential, Frequency, Inductance, Time,
};

/// PDN target impedance (Ω): `Z_target = V_ripple / I_transient`.
#[must_use]
pub fn target_impedance_ohm(v_ripple: f64, i_transient_a: f64) -> f64 {
    electra_board_field::pdn_budget::target_impedance(
        ElectricPotential::from_base(v_ripple),
        ElectricCurrent::from_base(i_transient_a),
    )
    .into_base()
}

/// Bulk hold-up capacitance (F) to bound rail droop to `dv` while supplying `i` for `dt`.
#[must_use]
pub fn holdup_capacitance_f(i_a: f64, dt_s: f64, dv: f64) -> f64 {
    electra_board_field::pdn_budget::holdup_capacitance(
        ElectricCurrent::from_base(i_a),
        Time::from_base(dt_s),
        ElectricPotential::from_base(dv),
    )
    .into_base()
}

/// Maximum routed distance (mm) from a decoupling capacitor to its bypassed pin to keep SRF >= `f_keep_hz`.
#[must_use]
pub fn max_decoupling_distance_mm(
    c_f: f64,
    f_keep_hz: f64,
    loop_nh_per_mm: f64,
    fixed_esl_h: f64,
) -> f64 {
    electra_board_field::pdn_budget::max_decoupling_distance(
        Capacitance::from_base(c_f),
        Frequency::from_base(f_keep_hz),
        Inductance::from_base(loop_nh_per_mm * 1e-9)
            / aequitas_014::systems::si::quantities::Length::from_unit::<
                aequitas_014::systems::si::units::Millimeter,
            >(1.),
        Inductance::from_base(fixed_esl_h),
    )
    .in_unit::<aequitas_014::systems::si::units::Millimeter>()
}
