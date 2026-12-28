use aequitas_014::systems::si::{
    quantities::{CurrentDensity, Energy, ThermodynamicTemperature},
    units::ElectronVolt,
};

/// Black's-equation relative electromigration MTTF, using A/mm² and eV.
/// `MTTF / MTTF_ref = (J_ref / J)^n · exp((E_a / k_B) · (1/T - 1/T_ref))`.
#[must_use]
pub fn black_mttf_relative(j_ref: f64, t_ref_k: f64, j: f64, t_k: f64, n: f64, ea_ev: f64) -> f64 {
    electra_board_field::ampacity::black_mttf_relative(
        CurrentDensity::from_base(j_ref * 1e6),
        ThermodynamicTemperature::from_base(t_ref_k),
        CurrentDensity::from_base(j * 1e6),
        ThermodynamicTemperature::from_base(t_k),
        n,
        Energy::from_unit::<ElectronVolt>(ea_ev),
    )
    .into_base()
}
