//! AC Coupling — high-frequency coplanar edge coupling check, delegating to [`electra_board::verify::ac_coupling`].

use aequitas_014::systems::si::quantities::ElectricalImpedance;
use electra_board::verify::AcCouplingPolicy;

use crate::board::Board;
use crate::geom::Point;

/// Parasitic AC coupling violation: low impedance at edge rate between switching line and GND.
#[derive(Debug, Clone, PartialEq)]
pub struct AcCouplingViolation {
    /// High-speed/HV switching net name.
    pub switching_net: String,
    /// Reference ground net name.
    pub ground_net: String,
    /// Estimated parasitic capacitance in pF.
    pub capacitance_pf: f64,
    /// Coupling impedance at switching edge rate.
    pub impedance_ohm: f64,
}

/// Results of parasitic AC coupling check.
#[derive(Debug, Clone, Default)]
pub struct AcCouplingReport {
    /// List of violations.
    pub violations: Vec<AcCouplingViolation>,
    /// Hotspot midpoints of violating segments.
    pub hotspots: Vec<Point>,
    /// True if all switching nets have coupling impedance >= 1000 Ohms.
    pub pass: bool,
}

/// `kwavers-driver` domain AC-coupling policy (`TRIG`, `OUT`, `TX` prefixes).
pub(crate) fn kwavers_ac_coupling_policy() -> AcCouplingPolicy {
    AcCouplingPolicy {
        edge_coupling_factor: 13_642.0,
        min_impedance: ElectricalImpedance::from_base(1000.0),
        switching_prefixes: &["TRIG", "OUT", "TX"],
    }
}

/// Estimates parasitic capacitance and impedance from high `dV/dt` switching tracks
/// to adjacent coplanar ground tracks on the same layer.
#[must_use]
pub fn parasitic_ac_coupling_check(board: &Board) -> AcCouplingReport {
    let inner = electra_board::verify::ac_coupling::parasitic_ac_coupling_check_with(
        board,
        &kwavers_ac_coupling_policy(),
    );
    AcCouplingReport {
        violations: inner
            .violations
            .into_iter()
            .map(|v| AcCouplingViolation {
                switching_net: v.switching_net,
                ground_net: v.ground_net,
                capacitance_pf: v.capacitance.into_base() * 1.0e12,
                impedance_ohm: v.impedance.into_base(),
            })
            .collect(),
        hotspots: inner.hotspots,
        pass: inner.pass,
    }
}
