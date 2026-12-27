//! The adversarial place↔route co-optimization loop ([`cooptimize`]) and its min-layer /
//! min-area variants, delegating to [`electra_board_field::pipeline`].

use std::cell::Cell;

use aequitas_014::systems::si::quantities::Power;
use electra_board_field::pipeline::{
    cooptimize_min_area_with, cooptimize_min_layers_with, cooptimize_with,
    role_footprint_dissipation, CoOptHooks,
};

#[cfg(test)]
pub(super) use electra_board_field::pipeline::grid_occupancy_shorts;

use crate::audit::critic::kwavers_audit_policy;
use crate::audit::detect_power::{
    detect_charge_recycling_violations_board, detect_charge_recycling_with_names,
    detect_pulse_skip_violations, detect_pulse_skip_with_params,
};
use crate::audit::fault_report::FaultReport;
use crate::board::Board;
use crate::geom::Nm;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;

use super::config::{role_footprint_dissipation_w, CoOpt};
use super::result::CoOptResult;

type DissipationFn = fn(&FootprintDef) -> f64;

thread_local! {
    static ACTIVE_DISSIPATION: Cell<Option<DissipationFn>> = const { Cell::new(None) };
    static ACTIVE_PULSE_SKIP: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
}

struct CoOptContextGuard {
    prev_diss: Option<DissipationFn>,
    prev_pulse_skip: Option<(f64, f64)>,
}

impl CoOptContextGuard {
    fn enter(dissipation: Option<DissipationFn>, rules: &DesignRules) -> Self {
        let prev_diss = ACTIVE_DISSIPATION.replace(dissipation);
        let prev_pulse_skip =
            ACTIVE_PULSE_SKIP.replace(Some((rules.max_skip_fraction, rules.pressure_error_tol)));
        Self {
            prev_diss,
            prev_pulse_skip,
        }
    }
}

impl Drop for CoOptContextGuard {
    fn drop(&mut self) {
        ACTIVE_DISSIPATION.set(self.prev_diss);
        ACTIVE_PULSE_SKIP.set(self.prev_pulse_skip);
    }
}

fn custom_dissipation_trampoline(ef: &electra_board::place::FootprintDef) -> Power {
    match ACTIVE_DISSIPATION.get() {
        Some(f) => Power::from_base(f(&FootprintDef::from_electra(ef.clone()))),
        None => role_footprint_dissipation(ef),
    }
}

fn kwavers_domain_audit(
    board: &Board,
    e_comps: &[electra_board::place::Component],
    e_lib: &[electra_board::place::FootprintDef],
    _e_rules: &electra_board::rules::DesignRules,
    report: &mut electra_board::audit::FaultReport,
) {
    let (cr, cr_pts) = detect_charge_recycling_with_names(
        board,
        e_comps.iter().filter_map(|c| {
            e_lib
                .get(c.fp)
                .map(|fp| (fp.name.as_str(), c.placement.pos))
        }),
    );
    let (ps, _) = ACTIVE_PULSE_SKIP
        .get()
        .map_or((0, Vec::new()), |(frac, tol)| {
            detect_pulse_skip_with_params(board, frac, tol)
        });
    report.hotspots.extend(cr_pts);
    report.risk_score += cr as f64 * 10.0 + ps as f64 * 8.0;
}

fn prepare_electra_inputs(
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    cfg: &CoOpt,
) -> (
    CoOptContextGuard,
    Vec<electra_board::place::Component>,
    Vec<electra_board::place::FootprintDef>,
    electra_board::rules::DesignRules,
    electra_board_field::pipeline::CoOpt,
    CoOptHooks,
) {
    let default_diss: fn(&FootprintDef) -> f64 = role_footprint_dissipation_w;
    let use_default = std::ptr::fn_addr_eq(cfg.dissipation_w, default_diss);
    let guard = CoOptContextGuard::enter((!use_default).then_some(cfg.dissipation_w), rules);
    let diss_fn: fn(&electra_board::place::FootprintDef) -> Power = if use_default {
        role_footprint_dissipation
    } else {
        custom_dissipation_trampoline
    };
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let e_rules = rules.to_electra();
    let e_cfg = cfg.to_electra(diss_fn);
    let hooks = CoOptHooks {
        audit_policy: kwavers_audit_policy(),
        domain_audit: Some(kwavers_domain_audit),
    };
    (guard, e_comps, e_lib, e_rules, e_cfg, hooks)
}

fn result_from_electra(
    er: electra_board_field::pipeline::CoOptResult,
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> CoOptResult {
    let comps: Vec<Component> = er
        .comps
        .into_iter()
        .map(|ec| Component {
            fp: ec.fp,
            nets: ec.nets,
            refdes: ec.refdes,
            placement: ec.placement,
            assoc_ic: ec.assoc_ic,
            locked: ec.locked,
            isolation_domain: ec.isolation_domain,
        })
        .collect();
    let (cr, _) = detect_charge_recycling_violations_board(&er.board, &comps, lib);
    let (ps, _) = detect_pulse_skip_violations(&er.board, rules);
    let report = FaultReport::from_electra_scored(er.report, cr, ps);
    CoOptResult {
        board: er.board,
        comps,
        report,
        legal: er.legal,
        complete: er.complete,
        rounds_run: er.rounds_run,
        layer_count: er.layer_count,
        layers_used: er.layers_used,
    }
}

/// Find the **fewest layers** that route the design complete + legal, trying `layer_options` in
/// ascending order (4-layer is the cheap commodity tier; only escalate when a design needs it).
/// Returns `None` when `layer_options` is empty; otherwise the first clean result, or the last
/// attempt if none is fully clean.
#[must_use]
pub fn cooptimize_min_layers(
    nets_template: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    cfg: &CoOpt,
    layer_options: &[usize],
) -> Option<CoOptResult> {
    let (_guard, e_comps, e_lib, e_rules, e_cfg, hooks) =
        prepare_electra_inputs(comps, lib, rules, cfg);
    cooptimize_min_layers_with(
        nets_template,
        &e_comps,
        &e_lib,
        &e_rules,
        &e_cfg,
        &hooks,
        layer_options,
    )
    .map(|er| result_from_electra(er, lib, rules))
}

/// Find the **smallest board area** from `sizes` (tried in ascending area order) that routes
/// complete, legal, hard-DRC-clean, and courtyard-clearance-clean.
#[must_use]
pub fn cooptimize_min_area(
    nets_template: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    cfg: &CoOpt,
    sizes: &[(Nm, Nm)],
) -> Option<CoOptResult> {
    let (_guard, e_comps, e_lib, e_rules, e_cfg, hooks) =
        prepare_electra_inputs(comps, lib, rules, cfg);
    cooptimize_min_area_with(
        nets_template,
        &e_comps,
        &e_lib,
        &e_rules,
        &e_cfg,
        &hooks,
        sizes,
    )
    .map(|er| result_from_electra(er, lib, rules))
}

/// Run the adversarial place↔route co-optimization loop, delegating to
/// [`electra_board_field::pipeline::cooptimize_with`].
#[must_use]
pub fn cooptimize(
    nets_template: &Board,
    comps: Vec<Component>,
    lib: &[FootprintDef],
    rules: &DesignRules,
    cfg: &CoOpt,
) -> CoOptResult {
    let (_guard, e_comps, e_lib, e_rules, e_cfg, hooks) =
        prepare_electra_inputs(&comps, lib, rules, cfg);
    let er = cooptimize_with(nets_template, e_comps, &e_lib, &e_rules, &e_cfg, &hooks);
    result_from_electra(er, lib, rules)
}
