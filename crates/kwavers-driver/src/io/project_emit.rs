//! KiCad project emission, delegating to [`electra_board::kicad::export`].

use std::path::Path;

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::{CreepageRule, DesignRules};

/// Write a complete KiCad project triple — `<stem>.kicad_pcb`, `<stem>.kicad_dru`, and
/// `<stem>.kicad_pro` — into the directory of `pcb_path`.
///
/// # Errors
///
/// Returns an I/O error when writing fails or `pcb_path` has no valid UTF-8 filename stem.
pub fn save_kicad_project(
    pcb_path: &Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    creepage: &CreepageRule,
) -> std::io::Result<()> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::save_kicad_project_with_options(
        pcb_path,
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
        creepage,
        &super::kicad_export_options(),
    )
}

/// Like [`save_kicad_project`] for a board that failed the manufacturing gate.
///
/// # Errors
///
/// Returns an I/O error when writing fails or `pcb_path` has no valid UTF-8 filename stem.
#[allow(clippy::too_many_arguments)]
pub fn save_kicad_project_flagged(
    pcb_path: &Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    creepage: &CreepageRule,
    label: &str,
) -> std::io::Result<()> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::save_kicad_project_flagged_with_options(
        pcb_path,
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
        creepage,
        label,
        &super::kicad_export_options(),
    )
}
