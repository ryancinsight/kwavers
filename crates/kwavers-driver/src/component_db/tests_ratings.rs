//! #1915: rating validation, voltage derating, per-scheme peak current, and per-part fields that
//! replaced part-number tables.

use super::tests::{bipolar, unipolar};
use super::*;
use crate::{LevelChoice, SwitchingScheme, VoltageDerating, VoltageRange};
use aequitas_014::systems::si::quantities::ElectricPotential;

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

/// STHVUP32 parallels its four half-bridges for 3-level drive (±800 mA) but drives each
/// independently in 5-level mode (±400 mA at most): "Programmable ±200 mA or ±400 mA or ±600 mA
/// or ±800 mA source and sink current in 3-level configuration (±400 mA or ±200 mA in 5-level
/// configuration)" (st.com STHVUP32 product page). The old single `i_max_a = 0.8` overstated the
/// default five-level drive twofold. HV7355's pulse-mode figure is the smaller of its P-channel
/// (1.4 A min.) and N-channel (1.5 A min.) saturation currents (#1920).
#[test]
fn peak_current_is_per_scheme() {
    let st = find_pulser("STHVUP32").expect("catalogued");
    let five = st.default_scheme().expect("five-level default");
    assert_eq!(five.n_levels(), 5);
    let current = |ic: &crate::PulserIc, s| ic.drive_mode(s).map(|m| m.peak_current_a());
    assert_eq!(current(st, five), Some(0.4));
    assert_eq!(current(st, SwitchingScheme::ReturnToZero), Some(0.8));
    let hv = find_pulser("HV7355K6-G").expect("catalogued");
    assert_eq!(current(hv, SwitchingScheme::TwoLevel), Some(1.4));
    assert_eq!(current(hv, SwitchingScheme::ReturnToZero), None);
    // Each waveform is listed once, though HV7355 has two two-level modes (pulse and CW).
    assert_eq!(hv.drive_modes.len(), 2);
    assert_eq!(
        hv.schemes().collect::<Vec<_>>(),
        [SwitchingScheme::TwoLevel]
    );
    for p in available_pulsers() {
        let schemes: Vec<_> = p.schemes().collect();
        assert!(
            schemes
                .iter()
                .enumerate()
                .all(|(i, s)| !schemes[..i].contains(s)),
            "{}",
            p.part_number
        );
        assert!(p.drive_modes.iter().all(|m| schemes.contains(&m.scheme)));
        assert!(
            p.drive_modes.iter().all(|m| m.peak_current_a() > 0.0),
            "{}",
            p.part_number
        );
    }
}

/// Pin capacitance and decoupling are catalog fields, so a part added to the catalog carries its
/// own figures instead of falling through a part-number `match` to a generic default.
#[test]
fn pin_capacitance_and_decoupling_read_the_catalog() {
    let expected = [
        ("HV7355K6-G", 15.0, 1.0),
        ("STHVUP32", 8.0, 0.47),
        ("MAX14815", 6.0, 0.33),
        ("STHV748S", 10.0, 0.47),
        ("MD1715", 20.0, 2.2),
        ("HV7360", 5.0, 0.22),
    ];
    for (pn, pf, uf) in expected {
        let p = find_pulser(pn).expect("catalogued");
        assert_eq!(output_pin_capacitance_pf(p), pf, "{pn}");
        assert_eq!(decoupling_per_ch_uf(p), uf, "{pn}");
    }
    let mut renamed = find_pulser("MD1715").expect("catalogued").clone();
    renamed.part_number = "MD1715-ALT";
    assert_eq!(output_pin_capacitance_pf(&renamed), 20.0);
    assert_eq!(decoupling_per_ch_uf(&renamed), 2.2);
}
