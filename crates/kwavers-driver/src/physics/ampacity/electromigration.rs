use aequitas_014::systems::si::quantities::ThermodynamicTemperature;

/// Black's-equation relative electromigration MTTF:
/// `MTTF / MTTF_ref = (J_ref / J)^n · exp((E_a / k_B) · (1/T - 1/T_ref))`.
#[must_use]
pub fn black_mttf_relative(j_ref: f64, t_ref_k: f64, j: f64, t_k: f64, n: f64, ea_ev: f64) -> f64 {
    electra_board_field::ampacity::black_mttf_relative(
        j_ref,
        ThermodynamicTemperature::from_base(t_ref_k),
        j,
        ThermodynamicTemperature::from_base(t_k),
        n,
        ea_ev,
    )
    .into_base()
}
