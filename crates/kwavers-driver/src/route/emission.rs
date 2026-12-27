//! Track + via emission from a [`RouteOutcome`] onto a [`Board`].

use crate::board::Board;
use crate::cost::RoutingCost;
use crate::route::pathfinder::{NetTerminals, RouteOutcome, Router};
use crate::rules::DesignRules;

impl<C: RoutingCost> Router<C> {
    /// Emit the routed tracks and vias of an outcome onto a board, using the design-rule widths.
    pub fn apply_to_board(
        &self,
        board: &mut Board,
        nets: &[NetTerminals],
        outcome: &RouteOutcome,
        rules: &DesignRules,
    ) {
        self.0
            .apply_to_board(board, nets, outcome, &rules.to_electra());
    }
}
