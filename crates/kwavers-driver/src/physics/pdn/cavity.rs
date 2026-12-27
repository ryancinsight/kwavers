//! PDN power-plane cavity-mode kernel, delegating to [`electra_board_field::pdn_budget`].

use aequitas_014::systems::si::quantities::{Dimensionless, Length};

/// Power-plane cavity resonance (Hz) for mode `(m, n)` of an `a × b` plane pair in dielectric `er`.
#[must_use]
pub fn plane_resonance_hz(a_m: f64, b_m: f64, er: f64, m: u32, n: u32) -> f64 {
    electra_board_field::pdn_budget::plane_resonance(
        Length::from_base(a_m),
        Length::from_base(b_m),
        Dimensionless::from_base(er),
        m,
        n,
    )
    .into_base()
}
