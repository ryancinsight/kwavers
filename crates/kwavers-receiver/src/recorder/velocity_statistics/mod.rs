//! Velocity field statistics for k-Wave parity recording modes.
//!
//! Provides the following operations:
//! - `accumulator`: `VelocityComponentStats` — online max/min/RMS accumulator.
//! - `sampled`:     `SampledVelocityStats` — sampled statistics at sensor positions.
//! - `interpolation` for the recorder’s two-point average.
//! - `spectral` for periodic half-cell interpolation.

mod accumulator;
mod interpolation;
mod sampled;
mod spectral;
mod validation;

#[cfg(test)]
mod tests;

pub use accumulator::{VelocityArray3Access, VelocityComponentStats};
pub(crate) use interpolation::linear_sample;
pub use interpolation::{
    interpolate_staggered_to_collocated, interpolate_staggered_to_collocated_linear,
};
pub use sampled::{PartialSampledVelocityStats, SampledVelocityStats};
pub use spectral::interpolate_staggered_to_collocated_spectral;
