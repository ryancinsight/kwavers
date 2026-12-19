//! #1915: rating validation and voltage derating.

use super::tests::{bipolar, unipolar};
use super::*;
use crate::{LevelChoice, SwitchingScheme, VoltageDerating, VoltageRange};
use aequitas::systems::si::quantities::ElectricPotential;

fn volts(v: f64) -> ElectricPotential {
    ElectricPotential::from_base(v)
}

/// `unipolar` / `bipolar` took `|peak|`, so a NaN peak gave a NaN rating that every comparison
/// silently failed and a negative peak was flipped; both are refused now, as `new` refuses them.
#[test]
fn rating_constructors_refuse_nan_and_negative_peaks() {
    for bad in [f64::NAN, f64::INFINITY, -100.0] {
        assert_eq!(VoltageRange::unipolar(volts(bad)), None, "{bad}");
        assert_eq!(VoltageRange::bipolar(volts(bad)), None, "{bad}");
    }
    let bi = bipolar(100.0);
    assert_eq!(
        (bi.negative(), bi.positive()),
        (volts(-100.0), volts(100.0))
    );
    assert_eq!(unipolar(0.0).peak_to_peak(), volts(0.0));
    assert_eq!(VoltageRange::new(volts(-5.0), volts(5.0)), None, "inverted");
}

/// A derating scales both rails toward ground; the factor must lie in `(0, 1]`.
#[test]
fn derating_scales_the_rails_and_gates_scheme_selection() {
    for bad in [0.0, -0.1, 1.01, f64::NAN] {
        assert_eq!(VoltageDerating::new(bad), None, "{bad}");
    }
    let d80 = VoltageDerating::new(0.8).expect("in (0, 1]");
    let r = bipolar(100.0).derated(d80);
    assert_eq!((r.negative(), r.positive()), (volts(-80.0), volts(80.0)));
    assert_eq!(
        bipolar(100.0).derated(VoltageDerating::NONE),
        bipolar(100.0)
    );
    assert_eq!(VoltageDerating::default(), VoltageDerating::NONE);
    let hv = find_pulser("HV7355K6-G").expect("catalogued");
    let two = LevelChoice::Levels(2);
    assert_eq!(
        hv.scheme_for(two, volts(150.0)),
        Some(SwitchingScheme::TwoLevel)
    );
    assert_eq!(hv.scheme_for_derated(two, volts(150.0), d80), None);
    assert_eq!(
        hv.scheme_for_derated(two, volts(120.0), d80),
        Some(SwitchingScheme::TwoLevel)
    );
}
