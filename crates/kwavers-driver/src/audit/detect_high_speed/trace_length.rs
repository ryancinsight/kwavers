//! High-speed trace-length detectors, migrated to [`electra_board::audit`].

#[cfg(test)]
mod tests {
    use crate::audit::audit;
    use crate::board::{Board, LayerId, NetClassKind, Track};
    use crate::geom::{GridSpec, Nm};
    use crate::rules::DesignRules;

    fn make_board_with_track(net_name: &str, class: NetClassKind, track_length_mm: f64) -> Board {
        let spec =
            GridSpec::cover(Nm::from_mm(100.0), Nm::from_mm(100.0), Nm::from_mm(0.5), 2).unwrap();
        let mut b = Board::new(spec);
        let net = b.add_net(net_name, class);
        let len = Nm::from_mm(track_length_mm);
        b.tracks.push(Track {
            start: crate::geom::Point::new(Nm(0), Nm(0)),
            end: crate::geom::Point::new(len, Nm(0)),
            width: Nm::from_mm(0.2),
            net,
            layer: LayerId(0),
        });
        b
    }

    /// At 100 MHz with εr = 4.5: λ/10 = 3×10¹⁷ / (10 · 10⁸ · √4.5) ≈ 141 mm.
    /// A CLK trace of 200 mm must be flagged; 50 mm must pass.
    #[test]
    fn flags_clk_trace_exceeding_lambda_10() {
        let long = make_board_with_track("CLK", NetClassKind::Signal, 200.0);
        let short = make_board_with_track("CLK", NetClassKind::Signal, 50.0);
        let mut rules = DesignRules::holohv();
        rules.high_speed_frequency_hz = 1.0e8;
        rules.dielectric_er = 4.5;
        let n_long = audit(&long, &[], &[], &rules).transmission_line_length_violations;
        let n_short = audit(&short, &[], &[], &rules).transmission_line_length_violations;
        assert_eq!(n_long, 1, "200 mm CLK trace at 100 MHz must be flagged");
        assert_eq!(n_short, 0, "50 mm CLK trace at 100 MHz must pass");
    }

    /// Nets that are neither high-speed nor clock-like must not be flagged
    /// even when their length exceeds λ/10.
    #[test]
    fn ignores_non_high_speed_nets() {
        let b = make_board_with_track("VCC", NetClassKind::Signal, 500.0);
        let rules = DesignRules::holohv();
        let n = audit(&b, &[], &[], &rules).transmission_line_length_violations;
        assert_eq!(n, 0, "power net VCC must not be flagged by λ/10 check");
    }

    /// Zero frequency makes the check vacuous.
    #[test]
    fn vacuous_when_frequency_is_zero() {
        let b = make_board_with_track("CLK", NetClassKind::Signal, 1000.0);
        let mut rules = DesignRules::holohv();
        rules.high_speed_frequency_hz = 0.0;
        let n = audit(&b, &[], &[], &rules).transmission_line_length_violations;
        assert_eq!(n, 0, "zero frequency makes check vacuous");
    }
}
