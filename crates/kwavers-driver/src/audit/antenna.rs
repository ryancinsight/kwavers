//! Copper-geometry audits, re-exported from [`electra_board::audit::antenna`].

pub use electra_board::audit::antenna::{copper_area_per_layer, copper_imbalance};

#[cfg(test)]
fn detect_antenna_impedance_mismatch(
    board: &crate::board::Board,
    rules: &crate::rules::DesignRules,
) -> (usize, Vec<crate::geom::Point>) {
    electra_board_field::audit::detect_antenna_impedance_mismatch(board, &rules.to_electra())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, LayerId, NetClassKind, Track};
    use crate::geom::{GridSpec, Nm, Point};
    use crate::rules::DesignRules;

    fn make_ant_board(track_width_mm: f64) -> Board {
        let spec =
            GridSpec::cover(Nm::from_mm(50.0), Nm::from_mm(50.0), Nm::from_mm(0.5), 2).unwrap();
        let mut b = Board::new(spec);
        let net = b.add_net("ANT_TX", NetClassKind::Signal);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(10.0), Nm(0)),
            width: Nm::from_mm(track_width_mm),
            net,
            layer: LayerId(0),
        });
        b
    }

    /// A 50-Ω microstrip on FR4 (εr=4.5, h=0.2 mm) has w≈0.374 mm.
    /// Tracks far outside this width must be flagged; a width very close to 0.374 mm must pass.
    #[test]
    fn flags_wide_antenna_trace_impedance_mismatch() {
        // 2.0 mm wide → very low Z (well under 10 Ω) → mismatch
        let b = make_ant_board(2.0);
        let rules = DesignRules::holohv();
        let (n, _) = detect_antenna_impedance_mismatch(&b, &rules);
        assert_eq!(n, 1, "2 mm wide ANT trace must fail 50-Ω check");
    }

    #[test]
    fn passes_matched_antenna_trace() {
        // 0.374 mm ≈ 50 Ω on standard 4-layer prepreg (εr=4.5, h=0.2 mm); tolerance ±10 Ω
        let b = make_ant_board(0.374);
        let rules = DesignRules::holohv();
        let (n, _) = detect_antenna_impedance_mismatch(&b, &rules);
        assert_eq!(n, 0, "0.374 mm wide ANT trace should be near 50 Ω");
    }

    #[test]
    fn ignores_non_ant_nets() {
        let spec =
            GridSpec::cover(Nm::from_mm(50.0), Nm::from_mm(50.0), Nm::from_mm(0.5), 2).unwrap();
        let mut b = Board::new(spec);
        let net = b.add_net("SPI_CLK", NetClassKind::Signal);
        b.tracks.push(Track {
            start: Point::new(Nm(0), Nm(0)),
            end: Point::new(Nm::from_mm(10.0), Nm(0)),
            width: Nm::from_mm(2.0),
            net,
            layer: LayerId(0),
        });
        let rules = DesignRules::holohv();
        let (n, _) = detect_antenna_impedance_mismatch(&b, &rules);
        assert_eq!(n, 0, "non-ANT nets must not be impedance-checked");
    }

    #[test]
    fn vacuous_when_target_impedance_is_zero() {
        let b = make_ant_board(2.0);
        let mut rules = DesignRules::holohv();
        rules.antenna_impedance_ohm = 0.0;
        let (n, _) = detect_antenna_impedance_mismatch(&b, &rules);
        assert_eq!(n, 0, "zero target impedance makes check vacuous");
    }
}
