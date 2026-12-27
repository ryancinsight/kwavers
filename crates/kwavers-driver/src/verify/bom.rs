//! BOM — bill-of-materials sanity, delegating to [`mod@electra_board::verify::bom`].

pub use electra_board::verify::bom::BomReport;

use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Validate the bill of materials: unique reference designators and 3D model completeness.
#[must_use]
pub fn bom(comps: &[Component], lib: &[FootprintDef]) -> BomReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::verify::bom::bom(&e_comps, &e_lib)
}
