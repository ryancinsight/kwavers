//! Heterogeneous medium with spatially-varying properties
//!
//! **Deep Hierarchical Architecture**: Following Rust Book Ch.7 per senior engineering standards
//! **Evidence-Based Refactoring**: 479-line monolith → focused submodules per GRASP principles

// Core structure definition
pub mod core;

// Specialized trait implementations
pub mod traits;

// Interpolation utilities
pub mod interpolation;

// Factory patterns for medium creation
pub mod factory;

// Domain-specific modules
pub mod constants;
mod ct;
pub mod tissue;

pub use core::{AbsorptionField, HeterogeneousMedium};
pub use ct::CtMediumBuilder;
pub use factory::{HeterogeneousFactory, TissueFactory};

// Height-map rasterizer (kwavers#1701)
pub mod rasterizer;

pub use rasterizer::{
    rasterize_height_map, RasterErrorReport, RasterLayer, RasterMaterial, RasterizedPlate,
};
