//! Keep-in — component-to-board-edge and copper-to-board-edge fit, delegating to [`mod@electra_board::verify::keepin`].

use aequitas_014::systems::si::units::Millimeter;

use crate::board::Board;
use crate::geom::Nm;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Board keep-in findings: components or routed copper crossing the board-edge keep-out.
#[derive(Debug, Clone, Default)]
pub struct KeepinReport {
    /// `(refdes, worst overhang past the keep-in boundary in mm)` for each offending component.
    pub edge_violations: Vec<(String, f64)>,
    /// `(feature, shortfall mm)` for routed copper whose outer edge enters the board-edge keep-out.
    pub copper_edge_violations: Vec<(String, f64)>,
    /// Whether every component and routed copper feature sits inside the board minus the edge margin.
    pub pass: bool,
}

/// Check that every component's placed courtyard and every routed copper feature lies inside the
/// board outline minus `margin`.
#[must_use]
pub fn keepin(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    margin: Nm,
) -> KeepinReport {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    let inner = electra_board::verify::keepin::keepin(board, &e_comps, &e_lib, margin);
    KeepinReport {
        edge_violations: inner
            .edge_violations
            .into_iter()
            .map(|(r, l)| (r, l.in_unit::<Millimeter>()))
            .collect(),
        copper_edge_violations: inner
            .copper_edge_violations
            .into_iter()
            .map(|(f, l)| (f, l.in_unit::<Millimeter>()))
            .collect(),
        pass: inner.pass,
    }
}
