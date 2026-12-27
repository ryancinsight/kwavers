//! The [`KiCadCli`] process wrapper, re-exported from [`electra_board::fabrication::kicad_cli`].

pub use electra_board::fabrication::kicad_cli::cli::{DrcOptions, KiCadCli};

#[cfg(test)]
pub use electra_board::fabrication::kicad_cli::cli::drc_args;

/// Locate `cmd` on `PATH` (for unit tests).
#[cfg(test)]
pub(super) fn locate_on_path(cmd: &str) -> Result<std::path::PathBuf, ()> {
    electra_board::fabrication::kicad_cli::cli::locate_on_path(cmd).ok_or(())
}
