//! Isolation — graph-based BFS galvanic isolation path check, delegating to [`electra_board::verify::isolation`].

pub use electra_board::verify::isolation::{IsolationPolicy, IsolationReport, IsolationViolation};

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// `kwavers-driver` domain galvanic-isolation policy (`HV7355`, `U1..U3`, `J_STACK`, `J2`, `U4`, `CPLD`, `FPGA`, `ISO`).
pub(crate) const fn kwavers_isolation_policy() -> IsolationPolicy {
    IsolationPolicy {
        hv_refdes_prefixes: &["U1", "U2", "U3"],
        hv_footprint_tokens: &["HV7355"],
        control_refdes_prefixes: &["J_STACK", "U4"],
        control_refdes_exact: &["J2"],
        control_footprint_tokens: &["CPLD", "FPGA"],
        barrier_refdes_prefixes: &["ISO", "J"],
        barrier_footprint_tokens: &[],
        infer_lv_domain_control: false,
    }
}

/// Perform BFS from all HV nets to verify no electrical path exists to low-voltage control nets
/// without crossing an explicit galvanic isolation barrier.
#[must_use]
pub fn schematic_isolation_bfs(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
) -> IsolationReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::verify::isolation::schematic_isolation_bfs_with(
        board,
        &e_comps,
        &e_lib,
        &kwavers_isolation_policy(),
    )
}
