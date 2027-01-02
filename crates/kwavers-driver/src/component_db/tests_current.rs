//! #1920: on-resistance and peak current are per drive mode, and the comparison checks each
//! part's load current against its mode's figure.

use aequitas_014::systems::si::quantities::ElectricPotential;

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
        (18.0, 18.0)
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

/// At 40 Vpp all paths are linear. Enumerate each cycle's actual destinations
/// independently of the loss model, including the two ground returns.
#[test]
fn sthvup32_ground_returns_replace_only_the_edges_into_zero() {
    let st = find_pulser("STHVUP32").expect("catalogued");
    for mode in st.drive_modes {
        let paths: &[f64] = match mode.scheme.n_levels() {
            2 => &[5.0, 4.0],
            3 => &[5.0, 23.0, 4.0, 23.0],
            5 => &[10.0, 10.0, 8.0, 23.0, 8.0, 8.0, 10.0, 23.0],
            _ => panic!("unexpected mode"),
        };
        let op = st.operating_point(mode, 2e6, 0.5, 50e-12, 40.0, 56.0);
        let d = pulser_dissipation(&op);
        let share = paths.iter().map(|r| 56.0 / (56.0 + r)).sum::<f64>() / paths.len() as f64;
        assert!(!d.current_limited && d.edges_settle());
        assert!((d.dynamic_series_r - d.dynamic_total * share).abs() < 1e-15);
        assert!((d.dynamic_device - d.dynamic_total * (1.0 - share)).abs() < 1e-15);
    }
}

/// 81 V steps through 100 Ω ask at most 81/104 A of the 0.8 A bridges,
/// but 81/123 A exceeds the clamp's modeled 0.64 A peak.
#[test]
fn sthvup32_clamp_can_limit_independently() {
    let st = find_pulser("STHVUP32").expect("catalogued");
    let mode = st.drive_mode(SwitchingScheme::ReturnToZero).expect("RTZ");
    let op = st.operating_point(mode, 2e6, 0.5, 50e-12, 162.0, 100.0);
    let d = pulser_dissipation(&op);
    assert!(d.current_limited && d.edges_settle());
    let clamp = 100.0 * 0.64 * (162.0 - 0.64 * 123.0) / (81.0 * 81.0);
    let share = (100.0 / 104.0 + 100.0 / 105.0 + 2.0 * clamp) / 4.0;
    assert!((d.dynamic_series_r - d.dynamic_total * share).abs() < 1e-15);
}

/// A 12° dwell at 2 MHz is 16.67 ns. The 14 ns bridges fit, while the
/// 18 ns ground clamp needs the longer dwell.
#[test]
fn sthvup32_settlement_uses_the_destination_dwell() {
    use crate::{DwellPattern, StaircaseAngles};
    let st = find_pulser("STHVUP32").expect("catalogued");
    let mode = st.drive_mode(SwitchingScheme::ReturnToZero).expect("RTZ");
    let mut op = st.operating_point(mode, 2e6, 0.5, 50e-12, 40.0, 56.0);
    for (degrees, expected_r, settles) in [(12.0_f64, 61.0, true), (168.0, 79.0, false)] {
        let angles = StaircaseAngles::return_to_zero(degrees.to_radians()).expect("valid");
        op.dwell = DwellPattern::Angles(angles);
        let d = pulser_dissipation(&op);
        assert_eq!(d.edges_settle(), settles);
        assert!((d.step_time_s - 1.0 / 60e6).abs() < 1e-18);
        assert!((d.edge_time_s - 50e-12 * expected_r * 100.0_f64.ln()).abs() < 1e-18);
    }
}

#[test]
fn comparison_excludes_unsettled_and_unreachable_waveforms() {
    use crate::{compare_pulsers_with_dwell, DwellPattern, LevelChoice};
    let compare = |pf, dwell| {
        compare_pulsers_with_dwell(
            96,
            volts(150.0),
            2.0,
            0.5,
            pf,
            LevelChoice::Levels(5),
            dwell,
        )
    };
    assert!(compare_pulsers(96, volts(150.0), 0.0, 0.5, 50.0).is_empty());
    assert!(compare_pulsers(96, volts(150.0), 2.0, -0.1, 50.0).is_empty());
    assert!(compare(-1.0, DwellPattern::EqualDwell).is_empty());
    assert!(!compare(50.0, DwellPattern::SineFollowing).is_empty());
    assert!(compare(1000.0, DwellPattern::SineFollowing).is_empty());
    assert!(compare(50.0, DwellPattern::ModulatedSine(0.75)).is_empty());
}
