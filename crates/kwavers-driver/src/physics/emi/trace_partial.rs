//! Partial self-inductance (Grover/IPC) for a straight rectangular trace,
//! delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::Length;

/// Partial self-inductance (nH) of a straight rectangular trace.
#[must_use]
pub fn trace_partial_inductance_nh(len_m: f64, width_m: f64, thickness_m: f64) -> f64 {
    electra_board_field::si_emi::trace_partial_inductance(
        Length::from_base(len_m),
        Length::from_base(width_m),
        Length::from_base(thickness_m),
    )
    .into_base()
        * 1.0e9
}
