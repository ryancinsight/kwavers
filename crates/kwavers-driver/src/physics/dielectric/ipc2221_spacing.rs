//! IPC-2221B Table 6-1 B2 (external uncoated, sea level to 3050 m) minimum spacing curve,
//! delegating to [`electra_board_field::dielectric`].

use aequitas_014::systems::si::quantities::ElectricPotential;

/// IPC-2221B minimum conductor spacing (mm) for peak working voltage `voltage_v` (V).
#[must_use]
pub fn ipc2221_min_spacing_mm(voltage_v: f64) -> f64 {
    electra_board_field::dielectric::ipc2221_min_spacing(ElectricPotential::from_base(voltage_v))
        .into_base()
        * 1.0e3
}
