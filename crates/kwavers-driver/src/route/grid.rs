//! The routing resource model: per-node occupancy, congestion history, and adjacency.

pub use electra_board::route::grid::{Grid, NodeId, Step};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{GridSpec, Nm};

    #[test]
    fn interior_node_has_four_planar_and_two_via_neighbours() {
        let spec =
            GridSpec::cover(Nm::from_mm(4.0), Nm::from_mm(4.0), Nm::from_mm(1.0), 4).unwrap();
        let g = Grid::new(spec);
        let mid = NodeId(spec.node_index(2, 2, 1));
        let mut nb = Vec::new();
        g.neighbors(mid, &mut nb);
        assert_eq!(nb.iter().filter(|s| !s.via && !s.diagonal).count(), 4);
        assert_eq!(nb.iter().filter(|s| s.via).count(), 2);
    }

    #[test]
    fn blocked_neighbour_is_not_enumerated() {
        let spec =
            GridSpec::cover(Nm::from_mm(4.0), Nm::from_mm(4.0), Nm::from_mm(1.0), 1).unwrap();
        let mut g = Grid::new(spec);
        let center = NodeId(spec.node_index(2, 2, 0));
        let right = NodeId(spec.node_index(3, 2, 0));
        g.block(right);
        let mut nb = Vec::new();
        g.neighbors(center, &mut nb);
        assert!(!nb.iter().any(|s| s.node == right));
    }

    #[test]
    fn reserve_edge_blocks_the_perimeter_ring() {
        let spec =
            GridSpec::cover(Nm::from_mm(5.0), Nm::from_mm(5.0), Nm::from_mm(0.5), 2).unwrap();
        let mut g = Grid::new(spec);
        g.reserve_edge(Nm::from_mm(1.0)); // 1.0 mm / 0.5 mm pitch => 2-cell ring
                                          // Corner and near-edge cells are blocked on every layer.
        for layer in 0..spec.nlayers {
            assert!(g.is_blocked(NodeId(spec.node_index(0, 0, layer))));
            assert!(g.is_blocked(NodeId(spec.node_index(1, 3, layer))));
            assert!(g.is_blocked(NodeId(spec.node_index(spec.nx - 1, 2, layer))));
        }
        // An interior cell well inside the margin is free.
        let cx = spec.nx / 2;
        let cy = spec.ny / 2;
        assert!(!g.is_blocked(NodeId(spec.node_index(cx, cy, 0))));
        // A neighbour enumeration from just inside the ring never yields a blocked edge cell.
        let mut nb = Vec::new();
        g.neighbors(NodeId(spec.node_index(2, 2, 0)), &mut nb);
        assert!(nb.iter().all(|s| !g.is_blocked(s.node)));
    }

    #[test]
    fn diagonal_neighbour_is_not_enumerated_by_default() {
        let spec =
            GridSpec::cover(Nm::from_mm(4.0), Nm::from_mm(4.0), Nm::from_mm(1.0), 1).unwrap();
        let g = Grid::new(spec);
        let mid = NodeId(spec.node_index(2, 2, 0));
        let mut nb = Vec::new();
        g.neighbors(mid, &mut nb);
        // Default: 4 axial only (no diagonals).
        assert_eq!(nb.iter().filter(|s| !s.via && !s.diagonal).count(), 4);
        assert_eq!(nb.iter().filter(|s| s.diagonal).count(), 0);
    }

    #[test]
    fn diagonal_routing_adds_four_diagonal_neighbours() {
        let spec =
            GridSpec::cover(Nm::from_mm(4.0), Nm::from_mm(4.0), Nm::from_mm(1.0), 1).unwrap();
        let mut g = Grid::new(spec);
        g.set_diagonal_routing(true);
        let mid = NodeId(spec.node_index(2, 2, 0));
        let mut nb = Vec::new();
        g.neighbors(mid, &mut nb);
        assert_eq!(
            nb.iter().filter(|s| !s.via && !s.diagonal).count(),
            4,
            "still 4 axial"
        );
        assert_eq!(
            nb.iter().filter(|s| s.diagonal).count(),
            4,
            "4 diagonal added"
        );
    }

    #[test]
    fn overuse_tracks_capacity() {
        let spec =
            GridSpec::cover(Nm::from_mm(2.0), Nm::from_mm(2.0), Nm::from_mm(1.0), 1).unwrap();
        let mut g = Grid::new(spec);
        let n = NodeId(0);
        assert_eq!(g.overuse(n), 0);
        g.claim(n, 0);
        assert_eq!(g.overuse(n), 0);
        g.claim(n, 1);
        assert_eq!(g.overuse(n), 1);
        assert_eq!(g.overused_nodes(), 1);
        g.release(n);
        assert_eq!(g.overuse(n), 0);
    }

    #[test]
    fn overuse_bitset_flags_only_overused_nodes() {
        let spec =
            GridSpec::cover(Nm::from_mm(2.0), Nm::from_mm(2.0), Nm::from_mm(1.0), 1).unwrap();
        let mut g = Grid::new(spec);
        let n0 = NodeId(0);
        let n1 = NodeId(1);
        g.claim(n0, 0);
        g.claim(n0, 1); // n0 overused: 2 claims > CAPACITY=1
        g.claim(n1, 2); // n1 legal: 1 claim ≤ CAPACITY
        let bits = g.overuse_bitset();
        assert!(bits[n0.0], "node 0 must be flagged overused");
        assert!(!bits[n1.0], "node 1 must not be flagged overused");
        // Releasing one claim on n0 brings it back to legal.
        g.release(n0);
        let bits2 = g.overuse_bitset();
        assert!(!bits2[n0.0], "node 0 must be legal after release");
    }

    #[test]
    fn accumulate_history_decays_cleared_nodes() {
        let spec =
            GridSpec::cover(Nm::from_mm(2.0), Nm::from_mm(2.0), Nm::from_mm(1.0), 1).unwrap();
        let mut g = Grid::new(spec);
        let n = NodeId(0);
        // Drive the node overused: two different nets on the same cell.
        g.claim(n, 0);
        g.claim(n, 1);
        assert_eq!(g.overuse(n), 1, "node must be overused");
        // Accumulate: history rises on the overused node.
        g.accumulate_history(1.0, 0.1);
        let h_after_overuse = g.history(n);
        assert!(
            h_after_overuse > 0.0,
            "history must increase on an overused node"
        );
        // Clear the overuse by releasing one claim.
        g.release(n);
        assert_eq!(g.overuse(n), 0, "node must be legal after release");
        // Accumulate with decay: history must shrink on the now-legal node.
        g.accumulate_history(1.0, 0.1);
        let h_after_decay = g.history(n);
        assert!(
            h_after_decay < h_after_overuse,
            "history must decay on a legal node: {h_after_decay:.4} < {h_after_overuse:.4}"
        );
        // With zero decay, history on a legal node is unchanged.
        let baseline = h_after_decay;
        g.accumulate_history(1.0, 0.0);
        assert_eq!(
            g.history(n),
            baseline,
            "zero decay must not change history on a legal node"
        );
    }
}
