//! # Unit types — exact board length plus `aequitas` SI quantities.
//!
//! Board-space coordinates stay in [`Nm`] (exact integer nanometres shared with
//! `electra_board`, matching KiCad's internal representation so design-rule
//! clearances are exact). Continuous physical quantities re-export
//! `aequitas_014::systems::si::quantities` directly rather than maintaining a second
//! unit wrapper in this crate (#1817).
//!
//! # Slice layout
//!
//! * `length` — the [`Nm`] exact integer board-space length newtype.
//! * `tests` — round-trip and dimensional-algebra checks for [`Nm`] and the
//!   re-exported `aequitas` quantities.

mod length;

#[cfg(test)]
mod tests;

pub use aequitas_014::systems::si::quantities::{
    AcousticImpedance, Capacitance, ElectricCharge, ElectricCurrent, ElectricPotential,
    ElectricalImpedance, Frequency, Inductance, Intensity, Power, TemperatureDifference,
    ThermodynamicTemperature,
};
pub use length::Nm;
