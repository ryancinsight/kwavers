//! Placement energy computation, delegating to [`electra_board::place::energy()`].

use super::config::{CongestionField, EnergyTerms, PlaceConfig};
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Evaluate the placement energy of `comps`.
#[must_use]
pub fn energy(
    comps: &[Component],
    lib: &[FootprintDef],
    cfg: &PlaceConfig,
    congestion: Option<&CongestionField>,
) -> EnergyTerms {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::place::energy(&e_comps, &e_lib, cfg, congestion)
}
