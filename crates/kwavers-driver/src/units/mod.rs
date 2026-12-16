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
