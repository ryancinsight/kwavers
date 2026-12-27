//! Copper-area DFM passes: ampacity widening, quietest-layer selection, and the ground-plane pour.

use electra_board::dfm::BoardBounds;

use crate::board::{Board, LayerId, NetId};
use crate::geom::{Nm, Point};

fn board_bounds(board: &Board) -> BoardBounds {
    let spec = board.spec;
    let w = (spec.nx as i64 - 1) * spec.pitch.0;
    let h = (spec.ny as i64 - 1) * spec.pitch.0;
    BoardBounds {
        min: Point::new(Nm(0), Nm(0)),
        max: Point::new(Nm(w), Nm(h)),
    }
}

/// Widen each routed track toward its **ampacity requirement** wherever clearance allows.
pub fn widen_for_ampacity(
    board: &mut Board,
    current_of: impl Fn(NetId) -> f64,
    dt_c: f64,
    oz: f64,
    min_clearance: Nm,
    edge_clearance: Nm,
) -> usize {
    let bounds = board_bounds(board);
    electra_board::dfm::widen_tracks(
        board,
        bounds,
        |net| {
            let i_rms = current_of(net);
            if i_rms <= 0.0 {
                Nm(0)
            } else {
                crate::physics::ampacity::ipc2221_min_width(i_rms, dt_c, oz, true)
            }
        },
        min_clearance,
        edge_clearance,
        Nm::from_mm(0.3),
    )
}

/// Pick the copper layer carrying the least routed track length (tie-break: lowest index).
#[must_use]
pub fn quietest_layer(board: &Board) -> LayerId {
    electra_board::dfm::quietest_layer(board, board.spec.nlayers)
}

/// Pour a `ground`-net plane on a single `layer`.
pub fn ground_pour(board: &mut Board, ground: NetId, inset: Nm, layer: LayerId) -> bool {
    let bounds = board_bounds(board);
    electra_board::dfm::ground_pour(
        board,
        bounds,
        board.spec.nlayers,
        ground,
        inset,
        Nm::from_mm(3.0),
        layer,
    )
}
