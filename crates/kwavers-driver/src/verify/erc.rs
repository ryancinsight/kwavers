//! ERC — netlist electrical-rule check, delegating to [`mod@electra_board::verify::erc`].

pub use electra_board::verify::erc::ErcReport;

use std::collections::HashMap;
use std::hash::BuildHasher;

use electra_board::verify::PinList;

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::place::symbol_import::PinMap;

/// Run the netlist ERC: flag unconnected pads, floating (single-terminal) nets, and power pins on
/// a non-power net.
#[must_use]
pub fn erc(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    symbol_pin_maps: &HashMap<String, PinMap, impl BuildHasher>,
) -> ErcReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let e_maps: HashMap<String, PinList> = symbol_pin_maps
        .iter()
        .map(|(k, pm)| (k.clone(), PinList::from(pm.pins.clone())))
        .collect();
    electra_board::verify::erc::erc(board, &e_comps, &e_lib, &e_maps)
}
