use aequitas_014::systems::si::quantities::{ElectricCurrent, Length, TemperatureDifference};

use crate::board::{Board, NetId};
use crate::geom::Nm;

/// Annealed copper electrical resistivity at 20 °C (Ω·m).
pub(crate) const COPPER_RESISTIVITY_OHM_M: f64 = 1.68e-8;

/// Copper thickness in metres for a weight in ounces (1 oz ≈ 34.8 µm).
#[inline]
#[must_use]
pub fn copper_thickness_m(copper_oz: f64) -> f64 {
    electra_board_field::ampacity::copper_thickness(
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
    )
    .into_base()
}

/// Minimum IPC-2221 track width for `current_a` at a `dt_c` °C rise.
#[must_use]
pub fn ipc2221_min_width(current_a: f64, dt_c: f64, copper_oz: f64, internal: bool) -> Nm {
    let width = electra_board_field::ampacity::ipc2221_min_width(
        ElectricCurrent::from_base(current_a),
        TemperatureDifference::from_base(dt_c),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        internal,
    );
    // Only the legacy grid API rounds. Electra checks the continuous threshold.
    Nm::from_length(width).unwrap_or(Nm(i64::MAX))
}

/// Current density (A/mm²) in a track of `width_m` and copper weight `copper_oz`.
#[must_use]
pub fn current_density_a_per_mm2(current_a: f64, width_m: f64, copper_oz: f64) -> f64 {
    electra_board_field::ampacity::current_density(
        ElectricCurrent::from_base(current_a),
        Length::from_base(width_m),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
    )
    .into_base()
        / 1e6
}

/// A net whose routed track width is below the IPC-2221 minimum for its current.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmpacityDeficit {
    /// The under-sized net.
    pub net: NetId,
    /// Narrowest routed width on the net (mm).
    pub actual_mm: f64,
    /// Required width for the net's current (mm).
    pub required_mm: f64,
}

/// Check every routed net against its ampacity requirement; return the deficits.
pub fn ampacity_check(
    board: &Board,
    current_a: impl Fn(NetId) -> f64,
    dt_c: f64,
    copper_oz: f64,
) -> Vec<AmpacityDeficit> {
    electra_board_field::ampacity::ampacity_check(
        board,
        |n| ElectricCurrent::from_base(current_a(n)),
        TemperatureDifference::from_base(dt_c),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        false,
    )
    .into_iter()
    .map(|d| AmpacityDeficit {
        net: d.net,
        actual_mm: d
            .actual
            .in_unit::<aequitas_014::systems::si::units::Millimeter>(),
        required_mm: d
            .required
            .in_unit::<aequitas_014::systems::si::units::Millimeter>(),
    })
    .collect()
}
