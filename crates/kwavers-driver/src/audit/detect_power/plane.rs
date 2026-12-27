//! Acoustic-pulser domain audit detectors (charge recycling and pulse skipping).

use crate::board::Board;
use crate::geom::Point;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;

/// Detect N-level pulser ICs missing a charge-recycling bus net over `(footprint_name, pos)` pairs.
pub(crate) fn detect_charge_recycling_with_names<'a>(
    board: &Board,
    placed: impl Iterator<Item = (&'a str, Point)>,
) -> (usize, Vec<Point>) {
    let has_cr_bus = board.nets.iter().any(|n| {
        let up = n.name.to_ascii_uppercase();
        up.starts_with("CHR")
            || up.starts_with("CR_")
            || up.starts_with("CHREC")
            || up.contains("CHARGE_RECYCLE")
            || up.contains("CHARGERECYCLE")
    });
    if has_cr_bus {
        return (0, Vec::new());
    }
    let mut count = 0;
    let mut pts = Vec::new();
    for (name, pos) in placed {
        if crate::component_db::names_charge_recycling_ic(name) {
            count += 1;
            pts.push(pos);
        }
    }
    (count, pts)
}

/// Detect N-level pulser ICs missing a charge-recycling bus net (`CHR*`, `CR_*`, `CHREC*`).
pub(crate) fn detect_charge_recycling_violations_board(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
) -> (usize, Vec<Point>) {
    detect_charge_recycling_with_names(
        board,
        comps.iter().filter_map(|comp| {
            lib.get(comp.fp)
                .map(|fp| (fp.name.as_str(), comp.placement.pos))
        }),
    )
}

/// Detect boards where the supplied pulse-skip fraction exceeds `pressure_error_tol`.
pub(crate) fn detect_pulse_skip_with_params(
    board: &Board,
    max_skip_fraction: f64,
    pressure_error_tol: f64,
) -> (usize, Vec<Point>) {
    if max_skip_fraction <= 0.0 {
        return (0, Vec::new());
    }
    let n_channels = board
        .nets
        .iter()
        .filter(|n| n.name.to_ascii_uppercase().starts_with("TX_"))
        .count();
    if n_channels == 0 {
        return (0, Vec::new());
    }
    let err = crate::pulse_skip::rms_pressure_error_fraction(n_channels, max_skip_fraction);
    if err > pressure_error_tol {
        (1, Vec::new())
    } else {
        (0, Vec::new())
    }
}

/// Detect boards where the configured pulse-skip fraction would exceed the 5 % RMS pressure
/// error tolerance.
pub(crate) fn detect_pulse_skip_violations(
    board: &Board,
    rules: &DesignRules,
) -> (usize, Vec<Point>) {
    detect_pulse_skip_with_params(board, rules.max_skip_fraction, rules.pressure_error_tol)
}
