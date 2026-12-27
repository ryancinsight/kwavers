//! Diagonal / corner geometry DFM passes: acid-trap chamfering and via-clearance resolution.

#[cfg(test)]
pub(crate) use electra_board::dfm::chamfer_diagonal_traps;

use crate::board::Board;
use crate::rules::DesignRules;

/// Detect and repair diagonal track segments that violate geometric copper clearance to
/// foreign-net vias.
pub fn resolve_diagonal_via_clearance(board: &mut Board, rules: &DesignRules) -> usize {
    electra_board::dfm::resolve_diagonal_via_clearance(board, rules.min_clearance)
}
