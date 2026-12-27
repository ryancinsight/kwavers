//! Commutation-loop scene walker, delegating to [`electra_board_field::si_emi`].

use crate::geom::Point;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// A device's commutation loop: its enclosed area and a representative location.
#[derive(Debug, Clone, Copy)]
pub struct CommutationLoop {
    /// Loop area (mm²).
    pub area_mm2: f64,
    /// First-order loop-inductance estimate (nH).
    pub inductance_nh: f64,
    /// Where the loop sits (the cap centre) — for hotspot feedback.
    pub at: Point,
}

/// Commutation loops for every decoupling cap tied to a device.
#[must_use]
pub fn commutation_loops(comps: &[Component], lib: &[FootprintDef]) -> Vec<CommutationLoop> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board_field::si_emi::commutation_loops(&e_comps, &e_lib)
        .into_iter()
        .map(|l| CommutationLoop {
            area_mm2: l.area.into_base() * 1.0e6,
            inductance_nh: l.inductance.into_base() * 1.0e9,
            at: l.at,
        })
        .collect()
}
