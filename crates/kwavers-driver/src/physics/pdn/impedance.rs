//! PDN parallel-bank impedance kernel, delegating to [`electra_board_field::pdn_budget`].

use aequitas_014::systems::si::quantities::{
    Capacitance, ElectricalImpedance, Frequency, Inductance,
};

/// Self-resonant frequency (Hz) of a capacitor with parasitic series inductance: `1/(2π√(LC))`.
#[must_use]
pub fn self_resonant_freq_hz(esl_h: f64, c_f: f64) -> f64 {
    electra_board_field::pdn_budget::self_resonant_frequency(
        Inductance::from_base(esl_h),
        Capacitance::from_base(c_f),
    )
    .into_base()
}

/// PDN impedance magnitude `|Z(f)|` (Ω) of a parallel capacitor bank at frequency `f_hz`.
#[must_use]
pub fn pdn_impedance_at_freq(caps: &[(f64, f64, f64)], f_hz: f64) -> f64 {
    let typed: Vec<_> = caps
        .iter()
        .map(|&(c, esr, esl)| {
            (
                Capacitance::from_base(c),
                ElectricalImpedance::from_base(esr),
                Inductance::from_base(esl),
            )
        })
        .collect();
    electra_board_field::pdn_budget::pdn_impedance_at_freq(&typed, Frequency::from_base(f_hz))
        .into_base()
}

/// Frequency (Hz) of the anti-resonant impedance peak between two capacitor stages.
#[must_use]
pub fn anti_resonance_hz(l_bulk_h: f64, c_local_f: f64) -> f64 {
    electra_board_field::pdn_budget::anti_resonance_frequency(
        Inductance::from_base(l_bulk_h),
        Capacitance::from_base(c_local_f),
    )
    .into_base()
}
