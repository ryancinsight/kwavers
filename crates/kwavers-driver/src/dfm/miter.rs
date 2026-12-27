//! The 90° → 135° corner-mitering DFM pass, delegating to [`electra_board::dfm::miter_right_angle_corners`].

use electra_board::dfm::PadObstacle;

use crate::board::Board;
use crate::geom::Nm;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;

/// Replace 90° H+V track junctions with mitered 135°–45°–135° bends.
pub fn miter_right_angle_corners(
    board: &mut Board,
    chamfer: Nm,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> usize {
    let obstacles: Vec<PadObstacle> = comps
        .iter()
        .flat_map(|oc| {
            let ofp = &lib[oc.fp];
            ofp.pads.iter().enumerate().map(move |(ok, opad)| {
                let opos = oc.pad_pos(lib, ok);
                let (opw, oph) = oc.placement.rot.apply_size(opad.size);
                let half_diag = (opw.0 as f64).hypot(oph.0 as f64) / 2.0;
                PadObstacle {
                    pos: opos,
                    radius: Nm(half_diag.round() as i64),
                    net: oc.nets[ok],
                }
            })
        })
        .collect();
    electra_board::dfm::miter_right_angle_corners(board, chamfer, &obstacles, rules.min_clearance)
}
