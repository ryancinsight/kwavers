//! #1920: how long a pulser edge takes to settle (constant-current slew, then an RC tail) and
//! how long the waveform gives it.

use super::*;

const C: f64 = 50e-12;
const R_S: f64 = 56.0;

/// A path that never saturates settles as a first-order RC: `τ·ln(1/ε)` with
/// `τ = (R_on + R_s)·C`, `ln 100 ≈ 4.6 τ` at the 1 % settle fraction, whatever the step.
#[test]
fn resistive_edge_settles_in_its_rc_tail() {
    let tau = (8.0 + R_S) * C;
    let want = tau * (1.0 / EDGE_SETTLE_FRACTION).ln();
    for step in [1.0, 150.0, 1.0e4] {
        let t = OutputPath::resistive(8.0).edge_time_s(step, R_S, C);
        assert!((t - want).abs() < 1e-12 * want, "{step} V: {t} vs {want}");
    }
    assert_eq!(OutputPath::resistive(8.0).edge_time_s(0.0, R_S, C), 0.0);
}

/// HV7355 pulse mode at 150 V through 56 Ω, by hand: the N-channel (3 Ω, 1.5 A) slews at 1.5 A
/// until `v₁ = 1.5·59 = 88.5 V` remain, `C·(150 − 88.5)/1.5 = 2.05 ns`, then settles from
/// 88.5 V to 1.5 V in `59·C·ln(88.5/1.5) = 12.03 ns`.
#[test]
fn saturated_edge_slews_then_settles() {
    let n = OutputPath::new(3.0, 1.5);
    let slew = C * (150.0 - 88.5) / 1.5;
    let tail = 59.0 * C * (88.5_f64 / 1.5).ln();
    let t = n.edge_time_s(150.0, R_S, C);
    assert!((t - (slew + tail)).abs() < 1e-12 * t, "{t}");
    assert!((slew - 2.05e-9).abs() < 1e-12 && (tail - 12.03e-9).abs() < 1e-11);
    // Continuous at the onset of saturation, and slower than the unclamped path above it.
    let onset = 1.5 * 59.0;
    let resistive = OutputPath::resistive(3.0);
    let at_onset = n.edge_time_s(onset, R_S, C);
    assert!((at_onset - resistive.edge_time_s(onset, R_S, C)).abs() < 1e-15);
    assert!(n.edge_time_s(150.0, R_S, C) > resistive.edge_time_s(150.0, R_S, C));
}

/// With no resistance the edge is pure constant-current slew, `t = C·ΔV·(1 − ε)/I_sat`, so
/// halving the saturation current doubles it.
#[test]
fn edge_without_resistance_is_pure_slew() {
    let t = OutputPath::new(0.0, 0.5).edge_time_s(150.0, 0.0, 1e-9);
    let want = 1e-9 * 150.0 * (1.0 - EDGE_SETTLE_FRACTION) / 0.5;
    assert!((t - want).abs() < 1e-15, "{t} vs {want}");
    assert!((OutputPath::new(0.0, 0.25).edge_time_s(150.0, 0.0, 1e-9) - 2.0 * want).abs() < 1e-15);
}

/// With every level held equally long a cycle's `2·(N − 1)` edges share the period: half a
/// period for two levels, a quarter for return-to-zero, an eighth for five levels.
#[test]
fn equal_dwell_step_time_follows_the_level_count() {
    let five = SwitchingScheme::five_level(0.85).expect("valid efficiency");
    let (f, eq) = (2.0e6, DwellPattern::EqualDwell);
    assert_eq!(SwitchingScheme::TwoLevel.step_time_s(f, eq), 250e-9);
    assert_eq!(SwitchingScheme::ReturnToZero.step_time_s(f, eq), 125e-9);
    assert_eq!(five.step_time_s(f, eq), 62.5e-9);
}

/// The default sine-following staircase holds its shortest level well under the equal split
/// (judge round 2 on #1936): return-to-zero holds 0 V for 60° (`T/6`, the 120° conduction-angle
/// wave, Mohan et al. 2003 ch. 8), five levels hold 0 V for `2·asin(¼)/2π·T ≈ T/12.4`, and a
/// two-level square wave keeps `T/2`. Before the fix every scheme got `1/(2f(N − 1))`, 1.5×
/// and 1.55× too long for the first two.
#[test]
fn sine_following_step_time_is_the_shortest_level_dwell() {
    let five = SwitchingScheme::five_level(0.85).expect("valid efficiency");
    let f = 2.0e6;
    let sine = DwellPattern::default();
    assert_eq!(sine, DwellPattern::SineFollowing);
    assert!((SwitchingScheme::TwoLevel.step_time_s(f, sine) - 0.5 / f).abs() < 1e-18);
    let rtz = SwitchingScheme::ReturnToZero.step_time_s(f, sine);
    assert!((rtz - 1.0 / (6.0 * f)).abs() < 1e-18, "{rtz}");
    let want_five = 2.0 * 0.25_f64.asin() / (2.0 * std::f64::consts::PI * f);
    let got_five = five.step_time_s(f, sine);
    assert!((got_five - want_five).abs() < 1e-18, "{got_five}");
    assert!((1.0 / (f * got_five) - 12.43).abs() < 0.01);
    // Four levels `±V, ±V/3`: ±V/3 is held from the zero crossing to asin(2/3).
    let four = SwitchingScheme::MultiLevel(MultiLevelDrive::new(4, 0.5).expect("valid"));
    let want_four = (2.0_f64 / 3.0).asin() / (2.0 * std::f64::consts::PI * f);
    assert!((four.step_time_s(f, sine) - want_four).abs() < 1e-18);
}

/// A return-to-zero conduction angle sets the zero dwell `π − θ` or the `±V` dwell `θ`,
/// whichever is shorter: 120° is the sine-following wave, 90° the equal split, 150° holds 0 V
/// for only `T/12`. Angles that do not fit the level count give a NaN step, which never settles.
#[test]
fn explicit_staircase_angles_set_the_dwell() {
    use std::f64::consts::PI;
    let f = 1.0e6;
    let rtz = |deg: f64| {
        let a = StaircaseAngles::return_to_zero(deg.to_radians()).expect("valid angle");
        SwitchingScheme::ReturnToZero.step_time_s(f, DwellPattern::Angles(a))
    };
    assert!((rtz(120.0) - 1.0 / (6.0 * f)).abs() < 1e-15);
    assert!((rtz(90.0) - 0.25 / f).abs() < 1e-15);
    assert!((rtz(150.0) - 1.0 / (12.0 * f)).abs() < 1e-15);
    assert!((rtz(30.0) - 1.0 / (12.0 * f)).abs() < 1e-15);
    assert!(StaircaseAngles::return_to_zero(PI).is_none());
    assert!(StaircaseAngles::return_to_zero(f64::NAN).is_none());
    assert!(StaircaseAngles::new(&[0.6, 0.3]).is_none());
    assert!(StaircaseAngles::new(&[0.0]).is_none());
    assert!(StaircaseAngles::new(&[0.1; 17]).is_none());
    let one = DwellPattern::Angles(StaircaseAngles::new(&[0.4]).expect("valid"));
    let five = SwitchingScheme::five_level(0.85).expect("valid efficiency");
    assert!(five.step_time_s(f, one).is_nan());
    let she = StaircaseAngles::new(&[0.2, 0.9]).expect("valid");
    let want = 0.4_f64.min(0.7).min(PI - 1.8) / (2.0 * PI * f);
    assert!((five.step_time_s(f, DwellPattern::Angles(she)) - want).abs() < 1e-18);
}

/// A 3 nF load on HV7355's pulse stage through 2 Ω at 150 V / 2 MHz: the P-channel slews at
/// 1.4 A for `3 nF·(150 − 1.4·10)/1.4 = 291 ns`, past the 250 ns half period, so the edge does
/// not finish; the same load on unclamped paths would settle in `4.6·30 ns = 138 ns`. At 50 pF
/// the current-limited edge settles in well under the half period.
#[test]
fn dissipation_reports_whether_edges_settle() {
    let op = PulserOp {
        drive_hz: 2.0e6,
        duty: 1.0,
        c_load_f: 3e-9,
        v_pp: 150.0,
        scheme: SwitchingScheme::TwoLevel,
        dwell: DwellPattern::default(),
        output: OutputStage {
            zero_clamp: None,
            source: OutputPath::new(8.0, 1.4),
            sink: OutputPath::new(3.0, 1.5),
        },
        r_series_ohm: 2.0,
        q_g_c: 0.0,
        v_gate: 0.0,
        q_rr_c: 0.0,
    };
    let d = pulser_dissipation(&op);
    assert!(d.current_limited && !d.edges_settle(), "{d:?}");
    assert_eq!(d.step_time_s, 250e-9);
    assert!(d.edge_time_s > 3e-9 * 136.0 / 1.4);
    let unclamped = pulser_dissipation(&PulserOp {
        output: OutputStage {
            zero_clamp: None,
            source: OutputPath::resistive(8.0),
            sink: OutputPath::resistive(3.0),
        },
        ..op
    });
    assert!(!unclamped.current_limited && unclamped.edges_settle());
    let light = pulser_dissipation(&PulserOp {
        c_load_f: 50e-12,
        r_series_ohm: 56.0,
        ..op
    });
    assert!(light.current_limited && light.edges_settle(), "{light:?}");
}

/// A return-to-zero edge of `4.6·(8 + 426) Ω·50 pF ≈ 100 ns` at 2 MHz fits the `T/4 = 125 ns`
/// an equal split would give but not the `T/6 ≈ 83 ns` the 120° conduction-angle wave holds
/// 0 V for, so the default dwell refuses it where the equal split passed it (#1920).
#[test]
fn return_to_zero_edge_is_checked_against_its_zero_dwell() {
    let op = PulserOp {
        drive_hz: 2.0e6,
        duty: 1.0,
        c_load_f: 50e-12,
        v_pp: 100.0,
        scheme: SwitchingScheme::ReturnToZero,
        dwell: DwellPattern::default(),
        output: OutputStage::resistive(8.0),
        r_series_ohm: 426.0,
        q_g_c: 0.0,
        v_gate: 0.0,
        q_rr_c: 0.0,
    };
    let d = pulser_dissipation(&op);
    assert!((d.edge_time_s - 99.9e-9).abs() < 0.1e-9, "{d:?}");
    assert!(!d.edges_settle(), "{d:?}");
    let equal = pulser_dissipation(&PulserOp {
        dwell: DwellPattern::EqualDwell,
        ..op
    });
    assert!(
        equal.edges_settle() && equal.step_time_s == 125e-9,
        "{equal:?}"
    );
}

#[test]
fn modulated_sine_matches_full_quarter_wave_enumeration() {
    for n in 2..=33 {
        let threshold = (n - 2) as f64 / (n - 1) as f64;
        for m in [f64::NAN, f64::INFINITY, -1.0, 0.0, threshold, 1.01] {
            assert!(DwellPattern::ModulatedSine(m)
                .shortest_dwell_fraction(n)
                .is_nan());
        }
        for fraction in [0.001, 0.1, 0.5, 1.0] {
            let m = threshold + fraction * (1.0 - threshold);
            let angles: Vec<_> = (1..=(n - 1) / 2)
                .map(|i| {
                    let h = (2 * i - n % 2) as f64;
                    (h / ((n - 1) as f64 * m)).asin()
                })
                .collect();
            let explicit = DwellPattern::Angles(StaircaseAngles::new(&angles).expect("angles"));
            let (a, b) = DwellPattern::ModulatedSine(m).path_fractions(n);
            let (x, y) = explicit.path_fractions(n);
            assert!((a - x).abs() < 1e-12, "{n} {m}");
            assert!(b == y || (b - y).abs() < 1e-12);
        }
    }
}
