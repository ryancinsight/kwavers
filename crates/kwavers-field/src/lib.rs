#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

pub mod bubble;
pub mod electromagnetic;
pub mod focal;
pub mod r#type;

pub use bubble::BubbleStateFields;
pub use electromagnetic::{EMFields, PoyntingVector};
pub use r#type::UnifiedFieldType;
pub mod operations;
pub use operations::{FieldOperations, FieldStatistics};
pub mod indices;
pub mod mapping;
pub mod wave;

// Re-export leto array types used by field modules.
/// Array types from [`leto`] used by the field modules, re-exported for
/// caller convenience.
pub use leto::{Array3, Array4, ArrayD, ArrayView3, ArrayViewMut3, VecStorage};
