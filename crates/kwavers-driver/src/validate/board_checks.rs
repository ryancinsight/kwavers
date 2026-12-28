//! Board-geometry physics checks, delegating to [`electra_board_field::validate::board_checks`].

pub use electra_board_field::validate::board_checks::ViaCensus;

use aequitas_014::systems::si::quantities::{ElectricCurrent, Length, TemperatureDifference};
use aequitas_014::systems::si::units::Millimeter;

use crate::board::{Board, NetId};
use crate::rules::DesignRules;

use super::check::Check;

/// Smallest edge/centre spacing (mm) between copper features of two *different* nets where at
/// least one is high-voltage.
#[must_use]
pub fn min_hv_spacing_mm(board: &Board) -> f64 {
    let d = electra_board_field::validate::min_hv_spacing(board);
    let m = d.into_base();
    if m.is_finite() {
        m * 1.0e3
    } else {
        m
    }
}

/// Worst-case ampacity headroom (mm) across all current-carrying non-plane nets.
#[must_use]
pub fn worst_ampacity_margin_mm(
    board: &Board,
    current_of: impl Fn(NetId) -> f64,
    dt_c: f64,
    copper_oz: f64,
) -> f64 {
    let d = electra_board_field::validate::worst_ampacity_margin(
        board,
        |n| ElectricCurrent::from_base(current_of(n)),
        TemperatureDifference::from_base(dt_c),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
    );
    let m = d.into_base();
    if m.is_finite() {
        m * 1.0e3
    } else {
        m
    }
}

/// The five **core** physics checks every tile shares.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn core_checks(
    peak_rise_k: f64,
    dt_max_k: f64,
    ampacity_margin_mm: f64,
    copper_imbalance: f64,
    copper_imbalance_max: f64,
    via_adjacency: usize,
    dangling: usize,
) -> Vec<Check> {
    electra_board_field::validate::core_checks(
        TemperatureDifference::from_base(peak_rise_k),
        TemperatureDifference::from_base(dt_max_k),
        Length::from_unit::<Millimeter>(ampacity_margin_mm),
        aequitas_014::systems::si::quantities::Dimensionless::from_base(copper_imbalance),
        aequitas_014::systems::si::quantities::Dimensionless::from_base(copper_imbalance_max),
        via_adjacency,
        dangling,
    )
}

/// Tally the board's vias by construction class and VIPPO fill status.
#[must_use]
pub fn via_census(board: &Board) -> ViaCensus {
    electra_board_field::validate::via_census(board)
}

/// HDI manufacturability check: the micro-via aspect ratio must stay within `rules.max_microvia_ar`.
#[must_use]
pub fn microvia_aspect_check(board: &Board, rules: &DesignRules, build_up_mm: f64) -> Check {
    electra_board_field::validate::microvia_aspect_check(
        board,
        &rules.to_electra(),
        Length::from_unit::<Millimeter>(build_up_mm),
    )
}

/// Total routed copper length (mm) on a net.
#[must_use]
pub fn net_length_mm(board: &Board, net: NetId) -> f64 {
    electra_board_field::validate::net_length(board, net).in_unit::<Millimeter>()
}

/// Length skew (mm) across a group of nets (`max_length - min_length`).
#[must_use]
pub fn group_skew_mm(board: &Board, nets: &[NetId]) -> f64 {
    electra_board_field::validate::group_skew(board, nets).in_unit::<Millimeter>()
}
