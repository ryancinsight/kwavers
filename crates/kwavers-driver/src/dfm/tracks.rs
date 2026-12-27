//! Track-geometry DFM passes: collinear merge, pad-entry stubs, body-junction splits, and dangling-stub + orphan-copper cleanup.

pub use electra_board::dfm::merge_collinear;
#[cfg(test)]
pub(crate) use electra_board::dfm::{remove_orphan_copper, split_track_body_junctions};

#[cfg(test)]
use electra_board::dfm::PadEntryAnchor;

use crate::board::Board;
#[cfg(test)]
use crate::place::component::Component;
#[cfg(test)]
use crate::place::footprint::FootprintDef;
#[cfg(test)]
use crate::rules::DesignRules;

/// Remove **dangling track stubs** — antennas.
pub fn trim_dangling_stubs(board: &mut Board) -> usize {
    electra_board::dfm::trim_dangling_stubs(board, board.spec.pitch)
}

/// Add short same-net entry stubs from each pad's exact centre to the grid node the router targets.
#[cfg(test)]
pub(crate) fn pad_entry_stubs(
    board: &mut Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> usize {
    let mut anchors = Vec::new();
    for c in comps {
        let fp = &lib[c.fp];
        for (k, pad) in fp.pads.iter().enumerate() {
            anchors.push(PadEntryAnchor {
                pos: c.pad_pos(lib, k),
                size: c.placement.rot.apply_size(pad.size),
                layers: pad.layers.clone(),
                net: c.nets[k],
            });
        }
    }
    electra_board::dfm::pad_entry_stubs(board, &anchors, &rules.to_electra())
}
