//! The [`CoOptResult`] returned by the co-optimization loop, delegating gating predicates to
//! [`electra_board_field::pipeline::CoOptResult`].

use aequitas_014::systems::si::quantities::Power;
use electra_board_field::pipeline::role_footprint_dissipation;

use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

use super::config::CoOpt;

/// Outcome of [`crate::pipeline::cooptimize`].
pub struct CoOptResult {
    /// Best routed board.
    pub board: crate::board::Board,
    /// The placement that produced it.
    pub comps: Vec<Component>,
    /// The adversarial critic's report on the best board.
    pub report: crate::audit::FaultReport,
    /// Whether the best routing is legal (no over-capacity).
    pub legal: bool,
    /// Whether the best routing connected every net.
    pub complete: bool,
    /// Rounds actually run.
    pub rounds_run: usize,
    /// Copper layers available in the stack this routed on.
    pub layer_count: usize,
    /// Distinct copper layers actually carrying routed copper (≤ `layer_count`).
    pub layers_used: usize,
}

impl CoOptResult {
    /// Convert to [`electra_board_field::pipeline::CoOptResult`].
    #[must_use]
    pub(crate) fn to_electra(&self) -> electra_board_field::pipeline::CoOptResult {
        electra_board_field::pipeline::CoOptResult {
            board: self.board.clone(),
            comps: self.comps.iter().map(Component::to_electra).collect(),
            report: self.report.to_electra(),
            legal: self.legal,
            complete: self.complete,
            rounds_run: self.rounds_run,
            layer_count: self.layer_count,
            layers_used: self.layers_used,
        }
    }

    /// True only when the routed result is safe to persist as an authoritative KiCad artifact.
    #[must_use]
    pub fn manufacturing_clean(&self, lib: &[FootprintDef], cfg: &CoOpt) -> bool {
        let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
        self.to_electra().manufacturing_clean(
            &e_lib,
            &cfg.to_electra(role_footprint_dissipation as fn(&_) -> Power),
        )
    }

    /// Human-readable reasons why [`Self::manufacturing_clean`] would reject this result.
    #[must_use]
    pub fn manufacturing_blockers(&self, lib: &[FootprintDef], cfg: &CoOpt) -> Vec<&'static str> {
        let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
        self.to_electra().manufacturing_blockers(
            &e_lib,
            &cfg.to_electra(role_footprint_dissipation as fn(&_) -> Power),
        )
    }
}
