//! Simulated-annealing component placement, delegating to [`mod@electra_board::place::anneal`].

pub use electra_board::place::AnnealParams;

use crate::place::component::Component;
use crate::place::energy::{CongestionField, EnergyTerms, PlaceConfig};
use crate::place::footprint::FootprintDef;

/// Anneal `comps` in place; returns the final energy breakdown.
pub fn anneal(
    comps: &mut [Component],
    lib: &[FootprintDef],
    cfg: &PlaceConfig,
    movable: &[usize],
    params: &AnnealParams,
    congestion: Option<&CongestionField>,
) -> EnergyTerms {
    let mut e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let terms =
        electra_board::place::anneal(&mut e_comps, &e_lib, cfg, movable, params, congestion);
    for (c, ec) in comps.iter_mut().zip(&e_comps) {
        c.placement = ec.placement;
    }
    terms
}
