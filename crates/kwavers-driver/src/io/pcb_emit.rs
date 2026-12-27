//! `.kicad_pcb` emission, delegating to [`electra_board::kicad::export`].

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;
use crate::rules::DesignRules;

/// Emit a complete KiCad PCB (`.kicad_pcb`) string.
#[must_use]
pub fn write_kicad_pcb(
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> String {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::write_kicad_pcb_with_options(
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
        &super::kicad_export_options(),
    )
}

/// Emit a `.kicad_pcb` file after checking for duplicate UUIDs.
///
/// # Errors
///
/// Returns an I/O error when writing fails or duplicate UUIDs are found.
pub fn save_kicad_pcb(
    path: &std::path::Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
) -> std::io::Result<()> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::save_kicad_pcb_with_options(
        path,
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
        &super::kicad_export_options(),
    )
}

/// Write a board that failed the manufacturing gate, stamped with a `DRC FAIL` banner on `F.Fab`.
///
/// # Errors
///
/// Returns an I/O error when writing fails or duplicate UUIDs are found.
pub fn save_kicad_pcb_flagged(
    path: &std::path::Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
    rules: &DesignRules,
    label: &str,
) -> std::io::Result<()> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::save_kicad_pcb_flagged_with_options(
        path,
        board,
        &e_comps,
        &e_lib,
        &rules.to_electra(),
        label,
        &super::kicad_export_options(),
    )
}
