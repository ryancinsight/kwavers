//! The DRC result model and JSON parser, re-exported from [`electra_board::fabrication::kicad_cli`].

pub use electra_board::fabrication::kicad_cli::drc::{DrcDefectCount, DrcReport};

#[cfg(test)]
pub use electra_board::fabrication::kicad_cli::drc::parse_drc_json;
