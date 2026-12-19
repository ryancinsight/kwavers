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

/// A cycle's `2·(N − 1)` edges share the period: half a period for two levels, a quarter for
/// return-to-zero, an eighth for five levels.
#[test]
fn step_time_follows_the_level_count() {
    let five = SwitchingScheme::five_level(0.85).expect("valid efficiency");
    let f = 2.0e6;
    assert_eq!(SwitchingScheme::TwoLevel.step_time_s(f), 250e-9);
    assert_eq!(SwitchingScheme::ReturnToZero.step_time_s(f), 125e-9);
    assert_eq!(five.step_time_s(f), 62.5e-9);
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
        output: OutputStage {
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
