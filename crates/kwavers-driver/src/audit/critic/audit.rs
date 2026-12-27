//! Board-level DFM / physics critic, delegating to [`electra_board_field::audit`] plus
//! domain-specific acoustic-pulser checks.

use electra_board::audit::AuditPolicy;

use crate::audit::detect_power::{
    detect_charge_recycling_violations_board, detect_pulse_skip_violations,
};
use crate::audit::fault_report::FaultReport;
use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;
use crate::verify::ac_coupling::kwavers_ac_coupling_policy;
use crate::verify::isolation::kwavers_isolation_policy;

/// Policy profile used by `kwavers-driver`'s acoustic-pulser board audits.
#[must_use]
pub(crate) fn kwavers_audit_policy() -> AuditPolicy {
    AuditPolicy {
        high_speed_prefixes: &["TRIG", "OUT", "TX"],
        clock_tokens: &["CLK", "_CLK", "CLOCK"],
        ac_coupling: kwavers_ac_coupling_policy(),
        isolation: kwavers_isolation_policy(),
    }
}

/// Run the full adversarial audit on a board + its placed components.
#[must_use]
pub fn audit(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> FaultReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let e_rules = rules.to_electra();
    let policy = kwavers_audit_policy();
    let ef =
        electra_board_field::audit::audit_with_policy(board, &e_comps, &e_lib, &e_rules, &policy);
    let (charge_recycling_violations, cr_pts) =
        detect_charge_recycling_violations_board(board, comps, lib);
    let (pulse_skip_violations, _) = detect_pulse_skip_violations(board, rules);
    FaultReport::from_electra(
        ef,
        charge_recycling_violations,
        pulse_skip_violations,
        cr_pts,
    )
}
