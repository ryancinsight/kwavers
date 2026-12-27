//! Conductive-anodic-filament (CAF) time-to-failure scaling, delegating to [`electra_board_field::dielectric`].

use aequitas_014::systems::si::quantities::{ElectricPotential, Length};

/// Relative conductive-anodic-filament (CAF) time-to-failure: `(spacing/s_ref)² · (v_ref/voltage)`.
#[must_use]
pub fn caf_ttf_relative(s_ref_mm: f64, v_ref: f64, spacing_mm: f64, voltage_v: f64) -> f64 {
    electra_board_field::dielectric::caf_ttf_relative(
        Length::from_base(s_ref_mm * 1.0e-3),
        ElectricPotential::from_base(v_ref),
        Length::from_base(spacing_mm * 1.0e-3),
        ElectricPotential::from_base(voltage_v),
    )
    .into_base()
}
