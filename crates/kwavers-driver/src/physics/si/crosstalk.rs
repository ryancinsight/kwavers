//! Crosstalk coupling and channel operating margin, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{ElectricPotential, Length};

/// Backward (near-end) crosstalk coupling coefficient between two parallel microstrips.
#[must_use]
pub fn crosstalk_coupling(spacing_m: f64, height_m: f64) -> f64 {
    electra_board_field::si_emi::crosstalk_coupling(
        Length::from_base(spacing_m),
        Length::from_base(height_m),
    )
    .into_base()
}

/// Channel operating margin (dB): `20·log10(V_signal / V_noise)`.
#[must_use]
pub fn channel_operating_margin_db(signal_v: f64, noise_v: f64) -> f64 {
    electra_board_field::si_emi::channel_operating_margin(
        ElectricPotential::from_base(signal_v),
        ElectricPotential::from_base(noise_v),
    )
    .square_law_power()
    .in_unit::<aequitas_014::systems::si::levels::Decibel>()
}
