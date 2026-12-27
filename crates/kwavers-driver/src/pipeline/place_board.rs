//! Placement → routing bridge, delegating to [`electra_board::pipeline::place_board`].

pub use electra_board::pipeline::place_board::RoutingInputs;

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;

/// Record placed pads on `board` and build the router terminals + pad-clearance halos.
pub fn place_to_board(
    board: &mut Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> RoutingInputs {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::pipeline::place_board::place_to_board(
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
    )
}
