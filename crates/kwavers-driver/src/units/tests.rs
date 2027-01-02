//! Tests for the `units` slice: the exact [`Nm`] board-length newtype and the
//! re-exported `aequitas` SI quantities (including affine temperature vs
//! linear temperature difference and derived electrical/acoustic units).

use super::*;
use aequitas_014::systems::si::units::{
    Ampere, Coulomb, DegreeCelsius, Farad, Henry, Hertz, Kelvin, Megahertz, Ohm, Rayl,
    SquareCentimeter, Volt, Watt, WattPerSquareMeter,
};
use aequitas_014::unit::{prefixes::Pico, Prefixed, Quotient};

#[test]
fn nm_mm_roundtrip_is_exact_at_micron() {
    assert_eq!(Nm::from_mm(1.27), Nm(1_270_000));
    assert_eq!(Nm(1_270_000).to_mm(), 1.27);
}

#[test]
fn nm_arithmetic_works() {
    let a = Nm::from_mm(2.5);
    let b = Nm::from_mm(1.5);
    assert_eq!(a + b, Nm::from_mm(4.0));
    assert_eq!(a - b, Nm::from_mm(1.0));
    assert_eq!(b * 3, Nm::from_mm(4.5));
    assert_eq!(-b, Nm(-1_500_000));
    assert_eq!(b.abs(), Nm::from_mm(1.5));
}

#[test]
fn electrical_quantities_satisfy_derived_laws() {
    let r = ElectricalImpedance::from_unit::<Ohm>(8.0_f64);
    let i = ElectricCurrent::from_unit::<Ampere>(1.5_f64);
    let v: ElectricPotential = r * i;
    assert!((v.in_unit::<Volt>() - 12.0).abs() < 1e-12);

    let p: Power = ElectricPotential::from_unit::<Volt>(150.0_f64) * i;
    assert!((p.in_unit::<Watt>() - 225.0).abs() < 1e-12);

    let c = Capacitance::from_unit::<Prefixed<Pico, Farad>>(50.0_f64);
    let q: ElectricCharge = c * ElectricPotential::from_unit::<Volt>(150.0_f64);
    assert!((q.in_unit::<Coulomb>() - 7.5e-9).abs() < 1e-18);

    let f = Frequency::from_unit::<Hertz>(2.0e6_f64);
    assert!((f.in_unit::<Megahertz>() - 2.0).abs() < 1e-12);
    let _l = Inductance::from_unit::<Henry>(1.0e-6_f64);
}

#[test]
fn temperature_distinguishes_point_and_difference() {
    let body = ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(37.0_f64);
    assert!((body.in_unit::<Kelvin>() - 310.15).abs() < 1e-12);
    assert!((body.in_affine_unit::<DegreeCelsius>() - 37.0).abs() < 1e-12);

    let ambient = ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(25.0_f64);
    let rise: TemperatureDifference = body - ambient;
    assert!((rise.in_unit::<Kelvin>() - 12.0).abs() < 1e-12);
    assert!((rise.in_unit::<DegreeCelsius>() - 12.0).abs() < 1e-12);
}

#[test]
fn acoustic_impedance_and_intensity_units() {
    let z = AcousticImpedance::from_unit::<Rayl>(1.48e6_f64);
    assert!((z.in_unit::<Rayl>() - 1.48e6).abs() < 1e-6);

    let intensity = Intensity::from_unit::<WattPerSquareMeter>(1.0e4_f64);
    assert!((intensity.in_unit::<Quotient<Watt, SquareCentimeter>>() - 1.0).abs() < 1e-12);
}
