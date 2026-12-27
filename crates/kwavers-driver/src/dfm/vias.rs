//! Via DFM passes: coincident-via dedup, teardrops, and plane-net via distribution.

use electra_board::dfm::ResolvedVia;

use crate::board::{Board, LayerId, NetId};
use crate::geom::Nm;
use crate::rules::DesignRules;

/// Merge vias that share a net and a position into one via spanning the union of their layer ranges.
pub fn dedup_vias(board: &mut Board, rules: &DesignRules) -> usize {
    let nlayers = board.spec.nlayers;
    electra_board::dfm::dedup_vias(board, |lo, hi| {
        let (from, to, kind, drill, diameter) = rules.resolve_via(lo.0, hi.0, nlayers);
        ResolvedVia {
            from,
            to,
            kind,
            drill,
            diameter,
        }
    })
}

/// Emit solid trapezoidal teardrop copper zones where tracks enter drilled features.
pub fn teardrops(board: &mut Board) -> usize {
    let anchor_tolerance = board.spec.pitch;
    let default_pad_radius = Nm((board.spec.pitch.0 as f64 * 0.45) as i64);
    electra_board::dfm::teardrops(board, anchor_tolerance, default_pad_radius)
}

/// Distribute a plane-backed net through its copper pour instead of routed tracks.
pub fn plane_distribute_net(
    board: &mut Board,
    net: NetId,
    plane_layers: &[LayerId],
    rules: &DesignRules,
) -> (usize, usize) {
    let nlayers = board.spec.nlayers;
    electra_board::dfm::plane_distribute_net(board, net, plane_layers, |lo, hi| {
        let (from, to, kind, drill, diameter) = rules.resolve_via(lo.0, hi.0, nlayers);
        ResolvedVia {
            from,
            to,
            kind,
            drill,
            diameter,
        }
    })
}
