//! `.kicad_dru` emission, delegating to [`electra_board::kicad::write_kicad_dru`].

use crate::rules::{CreepageRule, DesignRules};

/// Emit a KiCad custom design-rules (`.kicad_dru`) file matching [`DesignRules`], plus the
/// high-voltage creepage rule.
#[must_use]
pub fn write_kicad_dru(rules: &DesignRules, creepage: &CreepageRule) -> String {
    electra_board::kicad::write_kicad_dru(&rules.to_electra(), creepage)
}
