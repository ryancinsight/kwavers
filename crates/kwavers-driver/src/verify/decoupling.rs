//! Decoupling proximity — PDN constraint, delegating to [`electra_board::verify::decoupling`].

use aequitas_014::systems::si::{quantities::Length, units::Millimeter};

use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Decoupling-placement findings: bypass capacitors too far from the IC they decouple.
#[derive(Debug, Clone, Default)]
pub struct DecouplingReport {
    /// `(cap refdes, distance mm, budget mm)` for each decoupling cap beyond its proximity budget.
    pub far_caps: Vec<(String, f64, f64)>,
    /// Whether every decoupling cap is within its budget of its associated IC.
    pub pass: bool,
}

/// Check that each bypass capacitor associated with an IC sits within `max_dist_mm`.
#[must_use]
pub fn decoupling_proximity(
    comps: &[Component],
    lib: &[FootprintDef],
    max_dist_mm: f64,
) -> DecouplingReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let inner = electra_board::verify::decoupling::decoupling_proximity(
        &e_comps,
        &e_lib,
        Length::from_unit::<Millimeter>(max_dist_mm),
    );
    DecouplingReport {
        far_caps: inner
            .far_caps
            .into_iter()
            .map(|(r, d, b)| (r, d.in_unit::<Millimeter>(), b.in_unit::<Millimeter>()))
            .collect(),
        pass: inner.pass,
    }
}
