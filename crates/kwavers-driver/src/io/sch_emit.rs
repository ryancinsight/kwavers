//! `.kicad_sch` emission, delegating to [`electra_board::kicad::export`].

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Emit a KiCad schematic (`.kicad_sch`).
#[must_use]
pub fn write_kicad_sch(board: &Board, comps: &[Component], lib: &[FootprintDef]) -> String {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::write_kicad_sch_with_options(
        board,
        &e_comps,
        &e_lib,
        &super::kicad_export_options(),
    )
}

/// Emit the schematic to a file.
///
/// # Errors
///
/// Returns an I/O error when the serialized schematic cannot be written to `path`.
pub fn save_kicad_sch(
    path: &std::path::Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
) -> std::io::Result<()> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::kicad::export::save_kicad_sch_with_options(
        path,
        board,
        &e_comps,
        &e_lib,
        &super::kicad_export_options(),
    )
}
