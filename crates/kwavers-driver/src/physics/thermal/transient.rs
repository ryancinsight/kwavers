//! Lumped + transient thermal functions, delegating to [`electra_board_field::thermal`].

use aequitas_014::systems::si::quantities::{
    ElectricalImpedance, HeatCapacity, Power, ReciprocalTemperature, TemperatureDifference,
    ThermodynamicTemperature, Time,
};

type ThermalResistance = <TemperatureDifference as std::ops::Div<Power>>::Output;

/// Lumped first-order thermal time constant (s): `τ = R_th · C_th`.
#[must_use]
pub fn thermal_time_constant_s(r_th_k_per_w: f64, heat_capacity_j_per_k: f64) -> f64 {
    electra_board_field::thermal::thermal_time_constant(
        ThermalResistance::from_base(r_th_k_per_w),
        HeatCapacity::from_base(heat_capacity_j_per_k),
    )
    .into_base()
}

/// Transient temperature rise (K) at `time_s` toward `steady_k` with time constant `tau_s`.
#[must_use]
pub fn transient_rise_k(steady_k: f64, tau_s: f64, time_s: f64) -> f64 {
    electra_board_field::thermal::transient_rise(
        TemperatureDifference::from_base(steady_k),
        Time::from_base(tau_s),
        Time::from_base(time_s),
    )
    .into_base()
}

/// Total junction temperature (K) of a device from ambient, board heat rise, and package thermal resistance.
#[must_use]
pub fn junction_temperature_k(
    t_ambient_k: f64,
    board_rise_k: f64,
    theta_jc_k_per_w: f64,
    p_device_w: f64,
) -> f64 {
    electra_board_field::thermal::junction_temperature(
        ThermodynamicTemperature::from_base(t_ambient_k),
        TemperatureDifference::from_base(board_rise_k),
        ThermalResistance::from_base(theta_jc_k_per_w),
        Power::from_base(p_device_w),
    )
    .into_base()
}

/// Copper conductor resistance (Ω) corrected for operating temperature.
#[must_use]
pub fn temperature_derated_resistance(
    r_dc_ohm: f64,
    t_ref_k: f64,
    t_op_k: f64,
    alpha_k: f64,
) -> f64 {
    electra_board_field::thermal::temperature_derated_resistance(
        ElectricalImpedance::from_base(r_dc_ohm),
        ThermodynamicTemperature::from_base(t_ref_k),
        ThermodynamicTemperature::from_base(t_op_k),
        ReciprocalTemperature::from_base(alpha_k),
    )
    .into_base()
}
