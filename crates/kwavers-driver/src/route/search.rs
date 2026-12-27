//! Per-net shortest-path search under the negotiated-congestion cost, delegating to [`electra_board::route::search`].

pub use electra_board::route::search::{grow_tree, Scratch};

#[cfg(test)]
mod tests {
    use super::super::search_guards::{
        via_clips_foreign_diagonal_track, DIAGONAL_VIA_CLEARANCE_BUDGET_NM,
    };
    use super::*;
    use crate::board::{LayerId, NetClassKind};
    use crate::cost::RoutingCost;
    use crate::geom::{GridSpec, Nm, Point};
    use crate::route::grid::{Grid, NodeId};
    use std::collections::HashSet;

    /// A flat cost model: every node has base cost 1.0 regardless of position, layer, or class.
    /// Isolates the bend penalty and geometry terms from physics effects.
    struct FlatCost;
    impl RoutingCost for FlatCost {
        fn node_base(&self, _p: Point, _layer: LayerId, _class: NetClassKind) -> f64 {
            1.0
        }
    }

    fn grid_1l(nx: usize, ny: usize) -> Grid {
        let spec = GridSpec {
            nx,
            ny,
            nlayers: 1,
            pitch: Nm::from_mm(1.0),
            origin: Point::default(),
        };
        Grid::new(spec)
    }

    fn node(grid: &Grid, ix: usize, iy: usize) -> NodeId {
        NodeId(grid.spec().node_index(ix, iy, 0))
    }

    fn route(
        grid: &mut Grid,
        src_ix: usize,
        src_iy: usize,
        tgt_ix: usize,
        tgt_iy: usize,
    ) -> Vec<NodeId> {
        let src = HashSet::from([node(grid, src_ix, src_iy)]);
        let tgt = HashSet::from([node(grid, tgt_ix, tgt_iy)]);
        let mut scratch = Scratch::new(grid.len());
        grow_tree(
            grid,
            &FlatCost,
            NetClassKind::Signal,
            1,
            &src,
            &tgt,
            &HashSet::new(),
            &HashSet::new(),
            0.0,
            &mut scratch,
        )
        .expect("target reachable")
    }

    /// The admissible A\* heuristic must not compromise optimality: with a wall forcing a detour,
    /// the search returns a **minimum-length** path around it, not a greedy goal-ward dive into the
    /// obstacle. A non-admissible (over-estimating) heuristic would cut the detour short and return a
    /// longer path; this asserts the exact optimal edge count.
    ///
    /// Grid: 11×11, axial-only. A wall on column 5 blocks rows 0..=9, leaving a single gap at
    /// (5, 10). Routing (0,5) → (10,5) must climb to the gap and descend the far side.
    /// Every legal path crosses column 5 only at the gap, so the Manhattan-optimal length is
    /// `dist((0,5)->(5,10)) + dist((5,10)->(10,5)) = 10 + 10 = 20` edges ⇒ 21 nodes.
    #[test]
    fn astar_finds_optimal_detour_around_a_wall() {
        let mut grid = grid_1l(11, 11);
        for y in 0..10 {
            grid.block(node(&grid, 5, y));
        }
        let path = route(&mut grid, 0, 5, 10, 5);
        assert_eq!(path[0], node(&grid, 0, 5));
        assert_eq!(*path.last().unwrap(), node(&grid, 10, 5));
        // The path never touches a blocked wall cell.
        assert!(
            path.iter().all(|&n| {
                let (x, y, _) = grid.spec().node_coords(n.0);
                !(x == 5 && y < 10)
            }),
            "path must route through the gap, not the wall"
        );
        assert_eq!(
            path.len(),
            21,
            "A* must take the shortest legal detour (20 edges), got {} nodes",
            path.len()
        );
    }

    /// A\* is deterministic: the same query returns the identical path across runs (tie-breaking is
    /// total — `f`, then higher `g`, then node id — so equal-cost alternatives resolve reproducibly).
    #[test]
    fn astar_routing_is_deterministic() {
        let mut g1 = grid_1l(9, 9);
        let mut g2 = grid_1l(9, 9);
        assert_eq!(route(&mut g1, 0, 0, 8, 8), route(&mut g2, 0, 0, 8, 8));
    }

    /// The heuristic must actually *prune*: on a large open grid, goal-directed A\* settles only a
    /// thin band of nodes near the optimal path, whereas uninformed Dijkstra (h ≡ 0) floods almost
    /// the entire grid before reaching the far corner. We measure both directly — `grow_tree` is A\*,
    /// and seeding the heap with a zero heuristic via a degenerate single-cell target set is not
    /// available, so we compare A\* expansions against the grid size and assert a hard reduction.
    ///
    /// Grid: 40×40 open, axial. Optimal (0,0)→(39,39) path is 79 edges. A\* settles O(path) nodes in
    /// the goal direction; the assertion (< 40 % of the 1600 cells) fails for any non-pruning search.
    #[test]
    fn astar_heuristic_prunes_the_frontier() {
        let grid = grid_1l(40, 40);
        let src = HashSet::from([node(&grid, 0, 0)]);
        let tgt = HashSet::from([node(&grid, 39, 39)]);
        let mut scratch = Scratch::new(grid.len());
        let path = grow_tree(
            &grid,
            &FlatCost,
            NetClassKind::Signal,
            1,
            &src,
            &tgt,
            &HashSet::new(),
            &HashSet::new(),
            0.0,
            &mut scratch,
        )
        .expect("target reachable");
        // Optimal Manhattan path length on a 40×40 grid: 78 edges ⇒ 79 nodes.
        assert_eq!(path.len(), 79, "A* returns the optimal-length path");
        let settled = scratch.expansions();
        let cells = 40 * 40;
        assert!(
            settled < cells * 2 / 5,
            "A* must prune: settled {settled}/{cells} nodes (uninformed Dijkstra settles ~all)"
        );
    }

    /// Straight axial routing on a row grid produces the expected path with no bend penalty.
    ///
    /// Grid: 3×1 (no diagonal). Source=(0,0), target=(2,0).
    /// Only path: E→E. No diagonal, no bend penalty.
    /// Expected total cost: 2.0 (two unit edges, FlatCost base=1).
    #[test]
    fn straight_axial_path_no_bend_penalty() {
        let mut grid = grid_1l(3, 1);
        let path = route(&mut grid, 0, 0, 2, 0);
        assert_eq!(
            path,
            vec![node(&grid, 0, 0), node(&grid, 1, 0), node(&grid, 2, 0)]
        );
    }

    /// A right-angle (90°) turn does NOT trigger the bend penalty.
    ///
    /// Grid: 3×2 (no diagonal). Source=(0,0), target=(1,1).
    /// Cheapest path: N→E or E→N, both cost 2.0.
    /// The N→E path has dot(N,E)=0 and cross≠0, but dot>0 fails — no penalty.
    /// The E→N path has dot(E,N)=0 — no penalty.
    #[test]
    fn right_angle_turn_no_bend_penalty() {
        let mut grid = grid_1l(3, 2);
        let path = route(&mut grid, 0, 0, 1, 1);
        // Exactly 3 nodes (2 edges, cost 2.0 without any penalty)
        assert_eq!(path.len(), 3, "expected 2-step path, got {path:?}");
        assert_eq!(path[0], node(&grid, 0, 0));
        assert_eq!(*path.last().unwrap(), node(&grid, 1, 1));
    }

    /// The router prefers a straight diagonal path over any path that incurs a bend penalty.
    ///
    /// Grid: 3×3, diagonal routing enabled. Source=(0,0), target=(2,2).
    ///
    /// Candidate paths:
    ///   A (straight diagonal): NE→NE, nodes (0,0)→(1,1)→(2,2).
    ///      Cost: √2 + √2 = 2√2 ≈ 2.828. No bend penalty: at (1,1) incoming=NE,
    ///      outgoing=NE, cross=0 (straight through).
    ///   B (E then NE): E→NE, nodes (0,0)→(1,0)→(2,1)→….
    ///      At (1,0): incoming E=(1,0), outgoing NE=(1,1): dot=1>0, cross=1≠0 → +0.5 penalty.
    ///      Requires a third step to reach (2,2) — total ≥2.914.
    ///
    /// The router must choose path A, visiting (1,1).
    #[test]
    fn straight_diagonal_preferred_over_bent_path() {
        let mut grid = grid_1l(3, 3);
        grid.set_diagonal_routing(true);
        let path = route(&mut grid, 0, 0, 2, 2);
        // The straight diagonal path must pass through (1,1).
        let mid = node(&grid, 1, 1);
        assert!(
            path.contains(&mid),
            "expected straight-diagonal via (1,1), got {path:?}"
        );
        assert_eq!(
            path.len(),
            3,
            "expected 2-step straight diagonal, got {path:?}"
        );
    }

    /// A repeated diagonal in the same direction is a straight-through move (cross=0) and
    /// therefore does NOT incur the bend penalty, even though dot > 0.
    ///
    /// This is the canonical E→E (straight) check generalised to diagonal direction.
    /// Grid: 4×4, diagonal enabled. Source=(0,0), target=(3,3).
    /// Cheapest path: NE→NE→NE (three diagonal steps, cost=3√2, zero bend penalties).
    #[test]
    fn straight_diagonal_repeated_no_bend_penalty() {
        let mut grid = grid_1l(4, 4);
        grid.set_diagonal_routing(true);
        let path = route(&mut grid, 0, 0, 3, 3);
        // All four nodes must lie on the main diagonal.
        let expected: Vec<NodeId> = (0..4).map(|k| node(&grid, k, k)).collect();
        assert_eq!(path, expected, "expected diagonal highway, got {path:?}");
    }

    /// When only an acute-angle path exists, the router still finds it (penalty is soft, not
    /// a hard block).
    ///
    /// Grid: 2×2, diagonal enabled. Source=(0,0), target=(1,1).
    /// The direct diagonal NE: cost = √2 (source, no prev → no penalty).
    /// The axial path: N→E or E→N, cost = 2.0.
    /// Router picks the single-step diagonal.
    #[test]
    fn acute_penalty_does_not_block_when_no_alternative() {
        let mut grid = grid_1l(2, 2);
        grid.set_diagonal_routing(true);
        let path = route(&mut grid, 0, 0, 1, 1);
        // Single-step diagonal (no bend penalty on first move from source).
        assert_eq!(path.len(), 2, "expected direct diagonal, got {path:?}");
        assert_eq!(path[0], node(&grid, 0, 0));
        assert_eq!(path[1], node(&grid, 1, 1));
    }

    /// DONE↔PROG analogue: foreign net owns two **axial** neighbours of the proposed via
    /// (W at `(cx-1, cy)` and N at `(cx, cy+1)`), implying a 45° diagonal segment that
    /// arcs around the via's own cell. PathFinder's `occupancy`-driven overuse bitset never
    /// registers the geometry (no shared cell); without this converse guard, the via
    /// placement passes the search and external DRC catches the residue. The guard must
    /// reject.
    ///
    /// Grid: 3×3, 0.5 mm pitch, layer 0. Foreign net 2 owns cells (0,1)=(W of via) and
    /// (1,2)=(N of via). Segment: `(0, 0.5) → (0.5, 1.0)` mm. Proposed via column (1,1)
    /// centre `(0.5, 0.5)` mm. Foot of perpendicular: `(0.25, 0.75)`. Separation:
    /// √(0.25² + 0.25²) = 0.354 mm = 354_000 nm — strictly less than the 435_000 nm
    /// DRC-residue budget derived from the empirical DONE↔PROG gap.
    #[test]
    fn diagonal_versus_via_clearance_fires_on_done_prog_geometry() {
        let mut grid = grid_pitch(0.5, 3, 3);
        grid.claim(node(&grid, 0, 1), 2); // W of via (1,1), "DONE"
        grid.claim(node(&grid, 1, 2), 2); // N of via (1,1), "DONE"
                                          // Guard must fire at the DRC-residue budget (~0.435 mm).
        assert!(
            via_clips_foreign_diagonal_track(&grid, (1, 1, 0), 1, DIAGONAL_VIA_CLEARANCE_BUDGET_NM),
            "guard must fire when foreign net owns W and N of via (1,1)",
        );
        // Guard does not fire when the geometry already satisfies the budget (budget
        // strictly less than the perpendicular distance). Pins the threshold direction:
        // a negative margin is required for the guard to be conservative.
        assert!(
            !via_clips_foreign_diagonal_track(&grid, (1, 1, 0), 1, 200_000),
            "guard must not fire when budget is below the geometry distance (geometry already satisfies)",
        );
        // Guard does NOT fire if the diagonal belongs to OUR net (we own it ourselves).
        assert!(
            !via_clips_foreign_diagonal_track(
                &grid,
                (1, 1, 0),
                2,
                DIAGONAL_VIA_CLEARANCE_BUDGET_NM
            ),
            "guard must not fire when diagonal belongs to the routing net",
        );
    }

    /// Pins the **four** quadrant pair shapes. The diagonal-via residue class can occur with
    /// the foreign diagonal arcing any of the four 45° orientations around the proposed
    /// via column (thinker analysis). One regression per pair would silently underprotect
    /// three of the four quadrants; iterate all four.
    #[test]
    fn diagonal_versus_via_clearance_fires_on_every_quadrant_pair() {
        // Pairs of `v = (2, 2)` axial neighbours that form a diagonal: pick well-clear
        // candidates so every pair's perpendicular distance is below the budget.
        let v = (2_usize, 2_usize);
        // Each entry: (pair label, two cells in `(ix, iy)` for that pair around `v`).
        type QuadrantPair = (&'static str, (usize, usize), (usize, usize));
        let pairs: &[QuadrantPair] = &[
            ("W→N", (v.0 - 1, v.1), (v.0, v.1 + 1)),
            ("N→E", (v.0, v.1 + 1), (v.0 + 1, v.1)),
            ("E→S", (v.0 + 1, v.1), (v.0, v.1 - 1)),
            ("S→W", (v.0, v.1 - 1), (v.0 - 1, v.1)),
        ];
        for &(label, a, b) in pairs {
            let mut grid = grid_pitch(0.5, 5, 5);
            grid.claim(node(&grid, a.0, a.1), 99);
            grid.claim(node(&grid, b.0, b.1), 99);
            assert!(
                via_clips_foreign_diagonal_track(
                    &grid,
                    (v.0, v.1, 0),
                    1,
                    DIAGONAL_VIA_CLEARANCE_BUDGET_NM,
                ),
                "guard must fire for quadrant pair {label} around via ({}, {})",
                v.0,
                v.1,
            );
        }
    }

    /// No foreign diagonal anywhere → guard does nothing on an empty grid. Pins the no-op
    /// baseline so a future code change can't silently over-reject.
    #[test]
    fn diagonal_versus_via_clearance_safe_when_no_foreign_diagonal() {
        let grid = grid_pitch(0.5, 5, 5);
        assert!(!via_clips_foreign_diagonal_track(
            &grid,
            (2, 2, 0),
            1,
            DIAGONAL_VIA_CLEARANCE_BUDGET_NM,
        ));
    }

    /// Foreign net owns two *axial* neighbours (an axial segment, NOT a diagonal). The
    /// diagonal guard should NOT fire. Pins the type filter: a vertical or horizontal
    /// foreign segment adjacent to the via must not be over-rejected by a diagonal-specific
    /// guard — that's the job of [`crate::route::grid::Grid::near_foreign_via`].
    #[test]
    fn diagonal_versus_via_clearance_safe_for_axial_only_neighbours() {
        let mut grid = grid_pitch(0.5, 3, 3);
        grid.claim(node(&grid, 0, 1), 2);
        grid.claim(node(&grid, 1, 1), 2); // axial W↔E segment; not a diagonal
        assert!(!via_clips_foreign_diagonal_track(
            &grid,
            (1, 0, 0),
            1,
            DIAGONAL_VIA_CLEARANCE_BUDGET_NM,
        ));
    }

    /// Boundary handling: at the grid edge some of the 4 candidate pairs are out-of-bounds
    /// and the guard must skip them without panicking. Pins the per-pair bounds check so a
    /// future refactor that drops the check can't introduce undefined behaviour at edges.
    #[test]
    fn diagonal_versus_via_clearance_handles_grid_boundary_without_panic() {
        let mut grid = grid_pitch(0.5, 3, 3);
        // V = (0, 1) on the left edge. Three of the four candidate pairs extend to negative
        // x and must be skipped. The single in-bounds candidate pair is `N ↔ E` at
        // ((0, 2), (1, 1)). Foreign-claim both and confirm the guard fires via that pair.
        grid.claim(node(&grid, 0, 2), 99);
        grid.claim(node(&grid, 1, 1), 99);
        assert!(
            via_clips_foreign_diagonal_track(&grid, (0, 1, 0), 1, DIAGONAL_VIA_CLEARANCE_BUDGET_NM),
            "guard must fire for the in-bounds N↔E pair at edge (0, 1)",
        );
        // V at corner (0, 0): every candidate pair has at least one cell out-of-bounds.
        // Empty grid ⇒ nothing in-bounds fires ⇒ guard quiet. Pins OOB-skip behaviour at a
        // corner where 3 of the 4 pairs are entirely out-of-bounds.
        let corner = grid_pitch(0.5, 3, 3);
        assert!(!via_clips_foreign_diagonal_track(
            &corner,
            (0, 0, 0),
            1,
            DIAGONAL_VIA_CLEARANCE_BUDGET_NM,
        ));
    }

    /// Helper: build a single-layer `Grid` with a custom pitch (the default `grid_1l` is 1.0
    /// mm; the DONE↔PROG analogue needs the actual 0.5 mm scale to drive the budget check).
    fn grid_pitch(pitch_mm: f64, nx: usize, ny: usize) -> Grid {
        let spec = GridSpec {
            nx,
            ny,
            nlayers: 1,
            pitch: Nm::from_mm(pitch_mm),
            origin: Point::default(),
        };
        Grid::new(spec)
    }
}
