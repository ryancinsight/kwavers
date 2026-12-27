//! Import pin name↔number maps from KiCad `.kicad_sym` symbol files, delegating to [`electra_schematic::kicad::symbol`].

use electra_schematic::kicad::symbol::SymbolParseError;

/// Pin name↔number map for one symbol (a part's function pinout).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PinMap {
    /// `(function name, pad number)` pairs in file order. A name may repeat (e.g. several `GND` pins).
    pub pins: Vec<(String, String)>,
}

impl PinMap {
    /// The first pad number carrying function `name`, if any.
    #[must_use]
    pub fn number_of(&self, name: &str) -> Option<&str> {
        self.pins
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, num)| num.as_str())
    }

    /// Every pad number carrying function `name` (a power/ground net spans many pins).
    #[must_use]
    pub fn numbers_of(&self, name: &str) -> Vec<&str> {
        self.pins
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, num)| num.as_str())
            .collect()
    }

    /// The function name on pad `number`, if any.
    #[must_use]
    pub fn name_of(&self, number: &str) -> Option<&str> {
        self.pins
            .iter()
            .find(|(_, num)| num == number)
            .map(|(n, _)| n.as_str())
    }

    /// Number of pins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pins.len()
    }

    /// Whether the map is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }
}

/// Import the pin name↔number map from a `.kicad_sym` file.
///
/// # Errors
///
/// Returns `Err(crate::Error)` when the file cannot be read, contains an unclosed quoted token,
/// or yields zero pin entries.
pub fn import_symbol_pinmap(path: impl AsRef<std::path::Path>) -> Result<PinMap, crate::Error> {
    electra_schematic::kicad::symbol::import_symbol_pinmap(path)
        .map(|m| PinMap { pins: m.pins })
        .map_err(|err| match err {
            SymbolParseError::Io { path, source } => crate::error::manifest::io_at(path, source),
            SymbolParseError::Parse { offset, message } => {
                crate::error::manifest::parse_err(offset, message)
            }
            SymbolParseError::NoPins { path } => {
                crate::error::manifest::no_pins(path.unwrap_or_default())
            }
        })
}
