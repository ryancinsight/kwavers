//! Import manufacturer footprints from KiCad `.kicad_mod` files, delegating to [`electra_board::kicad::footprint_import`].

use electra_board::kicad::footprint_import::ImportError;

use crate::place::footprint::{FootprintDef, Role};

/// Import a real footprint from a `.kicad_mod` file into a [`FootprintDef`] with exact pads.
///
/// # Errors
///
/// Returns a parsing or I/O error when the footprint file cannot be read, is malformed, or
/// does not contain the pad and geometry data required to construct a valid footprint.
pub fn import_kicad_mod(
    path: impl AsRef<std::path::Path>,
    role: Role,
    power_pins: &[&str],
) -> Result<FootprintDef, crate::Error> {
    electra_board::kicad::footprint_import::import_kicad_mod(path, role, power_pins)
        .map(FootprintDef::from_electra)
        .map_err(|err| match err {
            ImportError::Io { path, source } => crate::error::manifest::io_at(path, source),
            ImportError::Parse(err) => crate::error::manifest::parse_err(err.offset, err.message),
            ImportError::InvalidRoot { message } => crate::error::manifest::parse_msg(message),
            ImportError::NoPads { path } => {
                crate::error::manifest::no_pads(path.unwrap_or_default())
            }
        })
}
