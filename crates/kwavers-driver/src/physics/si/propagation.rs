//! Propagation-delay / length-matching / risetime-degradation kernels, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{Dimensionless, Frequency, Length};

/// Microstrip propagation delay (s/m): `√εeff / c`.
#[must_use]
pub fn microstrip_delay_s_per_m(w: f64, h: f64, er: f64) -> f64 {
    electra_board_field::si_emi::microstrip_propagation_delay(
        Length::from_base(1.0),
        Length::from_base(w),
        Length::from_base(h),
        Dimensionless::from_base(er),
    )
    .into_base()
}

/// Whether two routed lengths (m) stay within a skew budget set by a timing resolution (s).
#[must_use]
pub fn within_skew(len_a_m: f64, len_b_m: f64, delay_s_per_m: f64, budget_s: f64) -> bool {
    ((len_a_m - len_b_m).abs() * delay_s_per_m) <= budget_s
}

/// Rise-time degradation (ps/m) imposed by skin-effect and dielectric losses on a microstrip.
#[must_use]
pub fn risetime_degradation_ps_per_m(
    w: f64,
    h: f64,
    er: f64,
    tan_delta: f64,
    freq_hz: f64,
    copper_oz: f64,
) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    let scale = if w > 1.0e-2 { 1.0e-3 } else { 1.0 };
    electra_board_field::si_emi::risetime_degradation(
        Length::from_base(w * scale),
        Length::from_base(h * scale),
        Dimensionless::from_base(er),
        Dimensionless::from_base(tan_delta),
        Frequency::from_base(freq_hz),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
    )
    .into_base()
        * 1e12
}
