//! IR-drop solver on a routed power net, delegating to [`mod@electra_board_field::thermal::ir_drop`].

use aequitas_014::systems::si::quantities::ElectricCurrent;
use electra_ac::conductor::Resistivity;

use crate::board::{Board, NetId};
use crate::physics::ampacity::ipc2221::COPPER_RESISTIVITY_OHM_M;

/// Worst-case IR drop on a power net.
#[derive(Debug, Clone, Copy)]
pub struct IrDrop {
    /// The power net analysed.
    pub net: NetId,
    /// Largest node-to-supply voltage drop (V).
    pub max_drop_v: f64,
}

/// Estimate IR drop on `net`.
#[must_use]
pub fn ir_drop(
    board: &Board,
    net: NetId,
    supply: crate::geom::Point,
    load_current_a: f64,
    copper_oz: f64,
    iters: usize,
) -> Option<IrDrop> {
    electra_board_field::thermal::ir_drop(
        board,
        net,
        supply,
        ElectricCurrent::from_base(load_current_a),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
        iters,
    )
    .map(|r| IrDrop {
        net: r.net,
        max_drop_v: r.max_drop.into_base(),
    })
}
