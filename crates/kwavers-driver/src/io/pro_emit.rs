//! `.kicad_pro` emission, delegating to [`electra_board::kicad::write_kicad_pro`].

use crate::rules::DesignRules;

/// Emit a minimal KiCad project (`.kicad_pro`) for `basename` (the file stem).
#[must_use]
pub fn write_kicad_pro(basename: &str, rules: &DesignRules) -> String {
    electra_board::kicad::write_kicad_pro(basename, &rules.to_electra())
}
