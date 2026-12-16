//! Electra owns exact board coordinates. Aequitas owns physical quantities.
//!
//! ```compile_fail
//! use kwavers_driver::ThermodynamicTemperature;
//! let t = ThermodynamicTemperature::from_base(310.15_f64);
//! let _ = t + t;
//! ```
//! ```compile_fail
//! use kwavers_driver::{driver::max_safe_duty, ThermodynamicTemperature, TemperatureDifference};
//! max_safe_duty(0.1, TemperatureDifference::from_base(20.), ThermodynamicTemperature::from_base(423.));
//! ```
mod length;
pub use aequitas::systems::si::quantities::{
    Capacitance, ElectricCharge, ElectricCurrent, ElectricPotential, ElectricalImpedance,
    Frequency, Inductance, Power, TemperatureDifference, ThermodynamicTemperature,
};
pub use length::Nm;

use aequitas::systems::si::{
    quantities::Length,
    units::{Millimeter, Nanometer},
};
/// Convert exact coordinates only as they enter physical calculations.
pub fn board_length(nm: Nm) -> Length {
    distance(nm.0 as f64)
}
pub(crate) fn distance(nm: f64) -> Length {
    Length::from_unit::<Nanometer>(nm)
}
pub(crate) fn distance_mm(nm: f64) -> f64 {
    distance(nm).in_unit::<Millimeter>()
}
