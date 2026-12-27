//! Assembly — component overlap, 3D model envelope, and side checks, delegating to [`mod@electra_board::verify::assembly`].

use aequitas_014::systems::si::units::Millimeter;
#[cfg(test)]
pub(super) use electra_board::verify::assembly::model_dims_mm;
pub use electra_board::verify::assembly::AssemblySideViolation;

use crate::geom::Nm;
use crate::place::component::{Component, ComponentClearanceViolation};
use crate::place::footprint::FootprintDef;

/// A footprint whose 3D model exceeds its courtyard:
/// `(footprint name, model (w, h) mm, courtyard (w, h) mm)`.
pub type OversizedModel = (String, (f64, f64), (f64, f64));

/// Assembly/manufacturing findings over placed component bodies.
#[derive(Debug, Clone, Default)]
pub struct AssemblyReport {
    /// Component pairs whose clearance-inflated courtyards overlap.
    pub clearance_violations: Vec<ComponentClearanceViolation>,
    /// Footprints whose 3D model body is larger than the declared courtyard.
    pub oversized_models: Vec<OversizedModel>,
    /// Components whose pad layer set violates the top-side assembly policy.
    pub side_violations: Vec<AssemblySideViolation>,
    /// Whether every assembly check passed.
    pub pass: bool,
}

/// Validate package assembly: courtyard spacing, 3D model body enclosure, and assembly side.
#[must_use]
pub fn assembly(
    comps: &[Component],
    lib: &[FootprintDef],
    courtyard_clearance: Nm,
) -> AssemblyReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let inner = electra_board::verify::assembly::assembly(&e_comps, &e_lib, courtyard_clearance);
    AssemblyReport {
        clearance_violations: inner
            .clearance_violations
            .into_iter()
            .map(|v| ComponentClearanceViolation {
                first: v.first,
                second: v.second,
                overlap_mm2: v.overlap.into_base() * 1.0e6,
            })
            .collect(),
        oversized_models: inner
            .oversized_models
            .into_iter()
            .map(|(n, (mw, mh), (cw, ch))| {
                (
                    n,
                    (mw.in_unit::<Millimeter>(), mh.in_unit::<Millimeter>()),
                    (cw.in_unit::<Millimeter>(), ch.in_unit::<Millimeter>()),
                )
            })
            .collect(),
        side_violations: inner.side_violations,
        pass: inner.pass,
    }
}
