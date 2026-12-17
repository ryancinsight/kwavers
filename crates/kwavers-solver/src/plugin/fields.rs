//! Plugin field data container
//!
//! Holds field data for plugins.

use kwavers_field::mapping::UnifiedFieldType;
use kwavers_source::SourceField;
use leto::{Array3, ArrayView3, ArrayViewMut3};

/// Unified field component that a source of kind `field` drives.
///
/// Single mapping from [`SourceField`] to the component-first field stack
/// layout ([`UnifiedFieldType`]); every solver that injects context sources
/// into an `Array4` field stack uses this one mapping.
#[must_use]
pub(crate) const fn source_field_component(field: SourceField) -> UnifiedFieldType {
    match field {
        SourceField::Pressure => UnifiedFieldType::Pressure,
        SourceField::VelocityX => UnifiedFieldType::VelocityX,
        SourceField::VelocityY => UnifiedFieldType::VelocityY,
        SourceField::VelocityZ => UnifiedFieldType::VelocityZ,
    }
}

/// Plugin field data container
#[derive(Debug, Clone)]
pub struct PluginFields {
    data: Array3<f64>,
}

impl PluginFields {
    #[must_use]
    pub fn new(data: Array3<f64>) -> Self {
        Self { data }
    }

    #[must_use]
    pub fn view(&self) -> ArrayView3<'_, f64> {
        self.data.view()
    }

    #[must_use]
    pub fn view_mut(&mut self) -> ArrayViewMut3<'_, f64> {
        self.data.view_mut()
    }
}
