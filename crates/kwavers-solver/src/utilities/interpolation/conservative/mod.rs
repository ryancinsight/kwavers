//! Conservative interpolation of cell averages on Cartesian grids.
//!
//! When the target covers the source, summing each column of the transfer
//! matrix times target cell volume yields the source cell volume. Outside
//! the common box the source is extended by zero.

mod interpolator;
mod mode;
#[cfg(test)]
mod tests;

pub use interpolator::UtilConservativeInterpolator;
pub use mode::ConservationMode;
