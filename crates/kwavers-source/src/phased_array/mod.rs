//! Phased-array source abstraction (kwavers #1715).
//!
//! A [`PhasedArray`] is what the array campaigns always meant to build:
//! a set of elements with positions, radiation directions and amplitude
//! weights, a composable [`PhaseLaw`], and a shared [`DriveWaveform`],
//! lowered on demand to the solver's [`crate::GridSource`].
//!
//! Before this type existed, every campaign (SSS array validation, SPP
//! audit, steered-vortex audit) hand-built the same lowering: enumerate
//! element positions, evaluate a phase law per element, sort the cells
//! into the solver's Fortran point order (k, then j, then i — undocumented
//! on `GridSource`, kwavers #1702), and materialise the dense
//! `(3, n_points, n_steps)` signal array. Three harnesses, three copies of
//! the convention, and one sign error already shipped and caught by hand
//! (the array-validation anti-focusing revision). The type owns the
//! convention now:
//!
//! - the phase law and its sign convention live in [`PhaseLaw`];
//! - the point ordering and signal materialisation live in `lowering`;
//! - solver paths are untouched — lowering produces exactly the
//!   `GridSource` the harnesses built by hand.
//!
//! # Example: the steered-vortex audit configuration
//!
//! ```
//! use kwavers_source::phased_array::{wavenumber, DriveWaveform, PhaseLaw, PhasedArray};
//!
//! let k = wavenumber(1.0e6, 1500.0);
//! let centre = [21.0e-3, 21.0e-3, 3.0e-3];
//! let target = [25.0e-3, 21.0e-3, 33.0e-3];
//! let law = PhaseLaw::new()
//!     .focusing(target, k)
//!     .helical(1, centre, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
//! let array = PhasedArray::disc(centre, [0.0, 0.0, 1.0], 12.0e-3, 1.5e-3)
//!     .with_phase_law(law)
//!     .with_waveform(DriveWaveform::new(1.0e6, 0.02).with_ramp_periods(6.0));
//! assert_eq!(array.element_count(), 197);
//! ```

mod array;
mod element;
mod lowering;
mod phase_law;
mod vector3;
mod waveform;

pub use array::PhasedArray;
pub use element::{ArrayElement, Directivity, RingSpec};
pub use lowering::ArraySlot;
pub use phase_law::{wavenumber, PhaseLaw, PhaseTerm};
pub use waveform::DriveWaveform;

#[cfg(test)]
mod tests;
