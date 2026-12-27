//! Transmission-line length checks (λ/10 threshold), delegating to [`electra_board_field::validate::transmission_line`].

use aequitas_014::systems::si::quantities::{Dimensionless, Frequency};
use aequitas_014::systems::si::units::Millimeter;

use crate::board::{Board, NetId};

/// Maximum routed length (mm) before a trace must be treated as a controlled-impedance
/// transmission line: `λ / 10 = c₀ / (10 · f · √εr)`.
#[must_use]
pub fn transmission_line_threshold_mm(freq_hz: f64, epsilon_r: Option<f64>) -> f64 {
    let l = electra_board_field::validate::transmission_line_threshold(
        Frequency::from_base(freq_hz),
        epsilon_r.map(Dimensionless::from_base),
    );
    let m = l.into_base();
    if m.is_finite() {
        m * 1.0e3
    } else {
        m
    }
}

/// A net whose routed length exceeds the λ/10 transmission-line threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionLineViolation {
    /// The net that is too long.
    pub net: NetId,
    /// Net name for display.
    pub net_name: String,
    /// Routed length of the net (mm).
    pub length_mm: f64,
    /// λ/10 threshold (mm).
    pub threshold_mm: f64,
}

impl TransmissionLineViolation {
    /// True when the net exceeds the threshold (the normal case after filtering).
    #[must_use]
    pub fn is_violation(&self) -> bool {
        self.length_mm > self.threshold_mm
    }

    /// Excess length over the threshold (mm); negative when within budget.
    #[must_use]
    pub fn excess_mm(&self) -> f64 {
        self.length_mm - self.threshold_mm
    }
}

/// Check every routed net in `board` against the λ/10 transmission-line threshold.
#[must_use]
pub fn check_transmission_line_lengths(
    board: &Board,
    freq_hz: f64,
    signal_nets: &[NetId],
    epsilon_r: Option<f64>,
) -> Vec<TransmissionLineViolation> {
    electra_board_field::validate::check_transmission_line_lengths(
        board,
        Frequency::from_base(freq_hz),
        signal_nets,
        epsilon_r.map(Dimensionless::from_base),
    )
    .into_iter()
    .map(|v| TransmissionLineViolation {
        net: v.net,
        net_name: v.net_name,
        length_mm: v.length.in_unit::<Millimeter>(),
        threshold_mm: v.threshold.in_unit::<Millimeter>(),
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, NetClassKind, Track};
    use crate::geom::{GridSpec, Nm, Point};

    fn tiny_board() -> (Board, NetId) {
        let spec = GridSpec::cover(Nm::from_mm(200.0), Nm::from_mm(200.0), Nm(250_000), 2)
            .expect("invariant: valid board dimensions");
        let mut b = Board::new(spec);
        let n = b.add_net("CLK", NetClassKind::Signal);
        (b, n)
    }

    // ── threshold derivation ──────────────────────────────────────────────

    #[test]
    fn threshold_100mhz_fr4_near_141mm() {
        // λ/10 at 100 MHz in FR4 (εᵣ = 4.5): c₀/(10·f·√εᵣ) = 2.998e8/(10·1e8·2.121) ≈ 141.3 mm
        let t = transmission_line_threshold_mm(100e6, None);
        assert!((t - 141.3).abs() < 1.0, "expected ≈141 mm, got {t:.2}");
    }

    #[test]
    fn threshold_1ghz_fr4_near_14mm() {
        let t = transmission_line_threshold_mm(1e9, None);
        assert!((t - 14.13).abs() < 0.2, "expected ≈14.1 mm, got {t:.2}");
    }

    #[test]
    fn threshold_zero_freq_is_infinity() {
        assert!(transmission_line_threshold_mm(0.0, None).is_infinite());
    }

    #[test]
    fn threshold_scales_with_epsilon_r() {
        // Higher εᵣ → shorter λ → tighter threshold.
        let fr4 = transmission_line_threshold_mm(1e9, None); // εᵣ = 4.5
        let higher = transmission_line_threshold_mm(1e9, Some(9.0)); // εᵣ = 9.0
        assert!(
            higher < fr4,
            "higher εᵣ must produce a shorter threshold; fr4={fr4:.2}, higher={higher:.2}"
        );
    }

    // ── check_transmission_line_lengths ──────────────────────────────────

    #[test]
    fn net_below_threshold_not_flagged() {
        let (mut board, net) = tiny_board();
        // Add a 5 mm track — well below the 1 GHz / FR4 threshold of ~14 mm.
        board.tracks.push(Track {
            start: Point::new(Nm::from_mm(0.0), Nm::from_mm(0.0)),
            end: Point::new(Nm::from_mm(5.0), Nm::from_mm(0.0)),
            width: Nm(250_000),
            layer: crate::board::LayerId(0),
            net,
        });
        let violations = check_transmission_line_lengths(&board, 1e9, &[], None);
        assert!(
            violations.is_empty(),
            "5 mm trace at 1 GHz must not trigger"
        );
    }

    #[test]
    fn net_above_threshold_flagged() {
        let (mut board, net) = tiny_board();
        // Add a 30 mm track — exceeds the 1 GHz / FR4 threshold of ~14 mm.
        board.tracks.push(Track {
            start: Point::new(Nm::from_mm(0.0), Nm::from_mm(0.0)),
            end: Point::new(Nm::from_mm(30.0), Nm::from_mm(0.0)),
            width: Nm(250_000),
            layer: crate::board::LayerId(0),
            net,
        });
        let violations = check_transmission_line_lengths(&board, 1e9, &[], None);
        assert_eq!(violations.len(), 1, "30 mm trace at 1 GHz must trigger");
        let v = &violations[0];
        assert_eq!(v.net_name, "CLK");
        assert!((v.length_mm - 30.0).abs() < 0.1, "length: {}", v.length_mm);
        assert!(
            v.excess_mm() > 0.0,
            "excess must be positive: {}",
            v.excess_mm()
        );
    }

    #[test]
    fn signal_nets_filter_limits_scope() {
        let (mut board, net) = tiny_board();
        let other = board.add_net("POWER", NetClassKind::Power);
        // POWER has a long trace, CLK has a short one.
        board.tracks.push(Track {
            start: Point::new(Nm::from_mm(0.0), Nm::from_mm(0.0)),
            end: Point::new(Nm::from_mm(50.0), Nm::from_mm(0.0)),
            width: Nm(500_000),
            layer: crate::board::LayerId(0),
            net: other,
        });
        board.tracks.push(Track {
            start: Point::new(Nm::from_mm(0.0), Nm::from_mm(5.0)),
            end: Point::new(Nm::from_mm(5.0), Nm::from_mm(5.0)),
            width: Nm(250_000),
            layer: crate::board::LayerId(0),
            net,
        });
        // Check only CLK — POWER should not appear even though it violates.
        let violations = check_transmission_line_lengths(&board, 1e9, &[net], None);
        assert!(
            violations.is_empty(),
            "CLK is short — filter to signal_nets must exclude POWER"
        );
    }

    #[test]
    fn unrouted_net_not_flagged() {
        let (board, net) = tiny_board();
        // No tracks for this net — zero length.
        let violations = check_transmission_line_lengths(&board, 100e6, &[net], None);
        assert!(violations.is_empty(), "unrouted net must not be flagged");
    }

    #[test]
    fn violation_fields_are_correct() {
        let (mut board, net) = tiny_board();
        board.tracks.push(Track {
            start: Point::new(Nm::from_mm(0.0), Nm::from_mm(0.0)),
            end: Point::new(Nm::from_mm(20.0), Nm::from_mm(0.0)),
            width: Nm(250_000),
            layer: crate::board::LayerId(0),
            net,
        });
        let violations = check_transmission_line_lengths(&board, 1e9, &[], None);
        assert_eq!(violations.len(), 1);
        let v = &violations[0];
        assert_eq!(v.net, net);
        assert!(v.is_violation());
        // threshold ≈ 14.13 mm; length = 20 mm; excess ≈ 5.87 mm
        let expected_excess = 20.0 - transmission_line_threshold_mm(1e9, None);
        assert!(
            (v.excess_mm() - expected_excess).abs() < 0.01,
            "excess: {} vs expected {}",
            v.excess_mm(),
            expected_excess
        );
    }
}
