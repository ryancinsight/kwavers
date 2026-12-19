//! #1920: on-resistance and peak current are per drive mode, and the comparison checks each
//! part's load current against its mode's figure.

use aequitas::systems::si::quantities::ElectricPotential;

use crate::{compare_pulsers, find_pulser, pulser_dissipation, CurrentRating, SwitchingScheme};

fn volts(v: f64) -> ElectricPotential {
    ElectricPotential::from_base(v)
}

/// HV7355 at 150 Vpp through 8 + 56 Ω asks 2.34 A of its P-channel and 2.54 A of its
/// N-channel, above the guaranteed 1.4 A / 1.5 A "Output saturation current" (Microchip HV7355
/// data sheet, MC = 1); the comparison flags it. At 80 Vpp (1.25 A / 1.36 A) it does not.
#[test]
fn compare_pulsers_flags_hv7355_at_150vpp() {
    let at = |v| {
        compare_pulsers(96, volts(v), 2.0, 0.5, 50.0)
            .into_iter()
            .find(|r| r.part_number == "HV7355K6-G")
            .expect("HV7355 fits 0 to +150 V")
    };
    let full = at(150.0);
    assert!(full.current_limited);
    assert!((full.peak_edge_current_a - 150.0 / 59.0).abs() < 1e-12);
    assert_eq!(full.current_rating, CurrentRating::GuaranteedMinimum);
    let low = at(80.0);
    assert!(!low.current_limited);
    assert!((low.peak_edge_current_a - 80.0 / 59.0).abs() < 1e-12);
}

/// STHVUP32's current is set by how many 200 mA half-bridges are paralleled ("it is possible to
/// use only one, two or three half-bridges [and] the peak current can be reduced to 200, 400 or
/// 600 mA", st.com), so on-resistance scales inversely with current: the 5-level 400 mA stage
/// (two half-bridges per level) has twice the 3-level 800 mA stage's (four in parallel), on both
/// paths. The catalog had one on-resistance for every mode.
#[test]
fn sthvup32_on_resistance_follows_the_paralleled_half_bridges() {
    let st = find_pulser("STHVUP32").expect("catalogued");
    let three = st
        .drive_mode(SwitchingScheme::ReturnToZero)
        .expect("3-level");
    let five = st
        .drive_mode(st.default_scheme().expect("five-level default"))
        .expect("5-level");
    assert_eq!(five.scheme.n_levels(), 5);
    for (p3, p5) in [
        (three.output.source, five.output.source),
        (three.output.sink, five.output.sink),
    ] {
        assert_eq!(p5.r_on_ohm, 2.0 * p3.r_on_ohm);
        assert_eq!(
            p5.r_on_ohm * p5.peak_current_a,
            p3.r_on_ohm * p3.peak_current_a
        );
    }
    assert!([three, five]
        .iter()
        .all(|m| m.current_rating == CurrentRating::Limit));
}

/// HV7355's MC pin: "When MC = 0, all the output stages drop the peak current to ±500mA for
/// low-voltage CW mode operation"; Drive Mode Control table and electrical characteristics give
/// RonP 18 Ω (8.0 Ω at MC = 1). The CW mode is catalogued after the pulse mode, which the scheme
/// selectors keep picking; evaluated explicitly, it is current-limited at 150 Vpp, not at 30 Vpp,
/// and puts more of the loss in the device than the pulse mode.
#[test]
fn hv7355_cw_mode_is_a_separate_drive_mode() {
    let hv = find_pulser("HV7355K6-G").expect("catalogued");
    let [pulse, cw] = hv.drive_modes else {
        panic!("HV7355 lists its pulse and CW modes");
    };
    assert_eq!(hv.drive_mode(SwitchingScheme::TwoLevel), Some(pulse));
    assert_eq!(
        (pulse.output.source.r_on_ohm, pulse.output.sink.r_on_ohm),
        (8.0, 3.0)
    );
    assert_eq!(
        (cw.output.source.r_on_ohm, cw.output.sink.r_on_ohm),
        (18.0, 22.0)
    );
    assert_eq!(cw.peak_current_a(), 0.5);
    let op = |m, v| hv.operating_point(m, 2.0e6, 1.0, 50e-12, v, 56.0);
    let (p150, c150) = (
        pulser_dissipation(&op(pulse, 150.0)),
        pulser_dissipation(&op(cw, 150.0)),
    );
    assert!(c150.current_limited && p150.current_limited);
    assert!(!pulser_dissipation(&op(cw, 30.0)).current_limited);
    assert_eq!(c150.dynamic_total, p150.dynamic_total);
    assert!(c150.dynamic_device > p150.dynamic_device);
}
