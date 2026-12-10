//! DICOM image loader.

mod ct_geometry;
mod dicom_ritk;
pub use ct_geometry::{load_head_ct_dicom, CtPlaneLandmarks, CtStackTilt};
pub mod loader;
#[cfg(test)]
mod tests;
pub mod types;

pub use loader::DicomImageLoader;
pub use types::{DicomMetadata, DicomModality};

#[cfg(test)]
mod ct_geometry_tests;
