//! Ground-via stitching detectors, migrated to [`electra_board::audit`].

#[cfg(test)]
mod tests {
    use crate::audit::audit;
    use crate::board::{Board, LayerId, NetClassKind, Track, Via, ViaKind};
    use crate::geom::{GridSpec, Nm, Point};
    use crate::rules::DesignRules;

    fn make_board() -> Board {
        let spec =
            GridSpec::cover(Nm::from_mm(50.0), Nm::from_mm(50.0), Nm::from_mm(0.5), 2).unwrap();
        Board::new(spec)
    }

    // ---- stitching density tests ----------------------------------------

    /// A 1 mm CLK track with a ground via at (0,0) and the track running from (0,0) to (1,0)
    /// in mm. spacing = 2.5 mm → the midpoint (0.5 mm) is within 2.5 mm → passes.
    #[test]
    fn passes_clk_track_with_nearby_ground_via() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        let gnd_net = b.add_net("GND", NetClassKind::Ground);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(1.0), Nm(0)),
            width: Nm::from_mm(0.2),
            net: hs_net,
            layer: LayerId(0),
        });
        b.vias.push(Via {
            pos: Point::new(Nm(0), Nm(0)),
            net: gnd_net,
            from: LayerId(0),
            to: LayerId(1),
            kind: ViaKind::Through,
            drill: Nm::from_mm(0.3),
            diameter: Nm::from_mm(0.5),
            filled: false,
        });
        let mut rules = DesignRules::holohv();
        rules.max_ground_via_stitching_spacing = Nm::from_mm(2.5);
        let n = audit(&b, &[], &[], &rules).ground_via_stitching_violations;
        assert_eq!(n, 0, "track within 2.5 mm of ground via must pass");
    }

    /// A 10 mm CLK track with no ground vias → every sample point fails → 1 violation.
    #[test]
    fn flags_clk_track_with_no_nearby_ground_via() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(10.0), Nm(0)),
            width: Nm::from_mm(0.2),
            net: hs_net,
            layer: LayerId(0),
        });
        let mut rules = DesignRules::holohv();
        rules.max_ground_via_stitching_spacing = Nm::from_mm(2.5);
        let n = audit(&b, &[], &[], &rules).ground_via_stitching_violations;
        assert_eq!(n, 1, "CLK track with no ground via must be flagged");
    }

    /// Non-high-speed nets are ignored even when far from all ground vias.
    #[test]
    fn ignores_non_high_speed_tracks() {
        let mut b = make_board();
        let sig_net = b.add_net("UART_TX", NetClassKind::Signal);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(10.0), Nm(0)),
            width: Nm::from_mm(0.2),
            net: sig_net,
            layer: LayerId(0),
        });
        let mut rules = DesignRules::holohv();
        rules.max_ground_via_stitching_spacing = Nm::from_mm(2.5);
        let n = audit(&b, &[], &[], &rules).ground_via_stitching_violations;
        assert_eq!(n, 0, "non-high-speed net must not be flagged");
    }

    /// Zero spacing makes the check vacuous.
    #[test]
    fn vacuous_when_spacing_is_zero() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(20.0), Nm(0)),
            width: Nm::from_mm(0.2),
            net: hs_net,
            layer: LayerId(0),
        });
        let mut rules = DesignRules::holohv();
        rules.max_ground_via_stitching_spacing = Nm(0);
        let n = audit(&b, &[], &[], &rules).ground_via_stitching_violations;
        assert_eq!(n, 0, "zero spacing makes check vacuous");
    }

    // ---- return-via count tests ------------------------------------------

    /// A high-speed layer-transition via with 2 ground return vias nearby passes min_count=2.
    #[test]
    fn passes_signal_via_with_sufficient_return_vias() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        let gnd_net = b.add_net("GND", NetClassKind::Ground);
        // Signal via at (10,10)
        b.vias.push(Via {
            pos: Point::new(Nm::from_mm(10.0), Nm::from_mm(10.0)),
            net: hs_net,
            from: LayerId(0),
            to: LayerId(1),
            kind: ViaKind::Through,
            drill: Nm::from_mm(0.3),
            diameter: Nm::from_mm(0.5),
            filled: false,
        });
        // Two ground transition vias nearby
        for dx in [0.5_f64, -0.5_f64] {
            b.vias.push(Via {
                pos: Point::new(Nm::from_mm(10.0 + dx), Nm::from_mm(10.0)),
                net: gnd_net,
                from: LayerId(0),
                to: LayerId(1),
                kind: ViaKind::Through,
                drill: Nm::from_mm(0.3),
                diameter: Nm::from_mm(0.5),
                filled: false,
            });
        }
        let mut rules = DesignRules::holohv();
        rules.min_signal_via_return_count = 2;
        let n = audit(&b, &[], &[], &rules).high_speed_via_return_count_violations;
        assert_eq!(n, 0, "2 return vias for min_count=2 must pass");
    }

    /// A high-speed layer-transition via with only 1 ground return via fails min_count=2.
    #[test]
    fn flags_signal_via_with_insufficient_return_vias() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        let gnd_net = b.add_net("GND", NetClassKind::Ground);
        // Signal via at origin
        b.vias.push(Via {
            pos: Point::new(Nm(0), Nm(0)),
            net: hs_net,
            from: LayerId(0),
            to: LayerId(1),
            kind: ViaKind::Through,
            drill: Nm::from_mm(0.3),
            diameter: Nm::from_mm(0.5),
            filled: false,
        });
        // Only ONE ground via nearby
        b.vias.push(Via {
            pos: Point::new(Nm::from_mm(0.5), Nm(0)),
            net: gnd_net,
            from: LayerId(0),
            to: LayerId(1),
            kind: ViaKind::Through,
            drill: Nm::from_mm(0.3),
            diameter: Nm::from_mm(0.5),
            filled: false,
        });
        let mut rules = DesignRules::holohv();
        rules.min_signal_via_return_count = 2;
        let n = audit(&b, &[], &[], &rules).high_speed_via_return_count_violations;
        assert_eq!(n, 1, "only 1 return via for min_count=2 must be flagged");
    }

    /// min_signal_via_return_count == 0 makes the check vacuous.
    #[test]
    fn vacuous_when_min_count_is_zero() {
        let mut b = make_board();
        let hs_net = b.add_net("CLK", NetClassKind::Signal);
        b.vias.push(Via {
            pos: Point::new(Nm(0), Nm(0)),
            net: hs_net,
            from: LayerId(0),
            to: LayerId(1),
            kind: ViaKind::Through,
            drill: Nm::from_mm(0.3),
            diameter: Nm::from_mm(0.5),
            filled: false,
        });
        let mut rules = DesignRules::holohv();
        rules.min_signal_via_return_count = 0;
        let n = audit(&b, &[], &[], &rules).high_speed_via_return_count_violations;
        assert_eq!(n, 0, "min_count=0 makes check vacuous");
    }
}
