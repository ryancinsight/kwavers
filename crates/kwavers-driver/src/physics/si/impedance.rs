//! Controlled-impedance characteristic values, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{Dimensionless, ElectricalImpedance, Length};

/// Effective relative permittivity of a microstrip of width `w` over height `h` in dielectric `er`.
#[must_use]
pub fn microstrip_eeff(w: f64, h: f64, er: f64) -> f64 {
    electra_board_field::si_emi::microstrip_effective_er(
        Length::from_base(w),
        Length::from_base(h),
        Dimensionless::from_base(er),
    )
    .into_base()
}

/// Characteristic impedance (Ω) of a microstrip (Hammerstad).
#[must_use]
pub fn microstrip_impedance(w: f64, h: f64, er: f64) -> f64 {
    electra_board_field::si_emi::microstrip_impedance(
        Length::from_base(w),
        Length::from_base(h),
        Dimensionless::from_base(er),
    )
    .into_base()
}

/// Characteristic impedance (Ω) of a centered stripline (Wadell approximation).
#[must_use]
pub fn stripline_impedance(w: f64, t: f64, b: f64, er: f64) -> f64 {
    electra_board_field::si_emi::stripline_impedance(
        Length::from_base(w),
        Length::from_base(t),
        Length::from_base(b),
        Dimensionless::from_base(er),
    )
    .into_base()
}

/// Differential (odd-mode) impedance (Ω) of a loosely-coupled microstrip pair.
#[must_use]
pub fn differential_microstrip_impedance(w: f64, h: f64, s: f64, er: f64) -> f64 {
    electra_board_field::si_emi::differential_microstrip_impedance(
        Length::from_base(w),
        Length::from_base(h),
        Length::from_base(s),
        Dimensionless::from_base(er),
    )
    .into_base()
}

/// Impedance target (Ω) for a controlled-impedance signal line.
#[must_use]
pub fn impedance_target(z_driver_ohm: f64, max_reflection_coef: f64) -> f64 {
    if z_driver_ohm <= 0.0 {
        return 0.0;
    }
    electra_board_field::si_emi::branch_match_impedance(
        ElectricalImpedance::from_base(z_driver_ohm),
        Dimensionless::from_base(max_reflection_coef),
    )
    .into_base()
}

/// Return loss (dB) at a controlled-impedance boundary.
#[must_use]
pub fn return_loss_db(z_driver: f64, z_line: f64) -> f64 {
    electra_board_field::si_emi::return_loss(
        ElectricalImpedance::from_base(z_driver),
        ElectricalImpedance::from_base(z_line),
    )
    .square_law_power()
    .in_unit::<aequitas_014::systems::si::levels::Decibel>()
}
