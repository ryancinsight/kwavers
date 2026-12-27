//! `io` slice facade — KiCad file emission and `.kicad_pcb` parsing, delegating to [`electra_board::kicad`].

pub use electra_board::kicad::duplicate_pcb_uuids;

pub use crate::geom::{mechanical_features, MechFeature, MechKind};

/// KiCad export options stamping [`crate::ssot`] generator name and format versions.
pub(super) fn kicad_export_options() -> electra_board::kicad::KiCadExportOptions {
    electra_board::kicad::KiCadExportOptions {
        generator: crate::ssot::KICAD_GENERATOR_NAME.to_owned(),
        pcb_version: crate::ssot::KICAD_PCB_FORMAT_VERSION.to_owned(),
        sch_version: crate::ssot::KICAD_SCH_FORMAT_VERSION.to_owned(),
    }
}

pub mod dru_emit;
pub mod pcb_emit;
pub mod pcb_parse;
pub mod pro_emit;
pub mod project_emit;
pub mod sch_emit;

pub use dru_emit::write_kicad_dru;
pub use pcb_emit::{save_kicad_pcb, save_kicad_pcb_flagged, write_kicad_pcb};
pub use pcb_parse::parse_kicad_pcb;
pub use pro_emit::write_kicad_pro;
pub use project_emit::{save_kicad_project, save_kicad_project_flagged};
pub use sch_emit::{save_kicad_sch, write_kicad_sch};

#[cfg(test)]
mod tests;
