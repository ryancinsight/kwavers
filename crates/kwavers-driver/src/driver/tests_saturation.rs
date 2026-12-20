//! #1920: the saturation-aware split of an edge's `½·C·ΔV²` loss between a current-clamped
//! output path and the series resistor, and the per-waveform edge step.

use super::*;

/// Below saturation the split is the resistive `R_s/(R_on + R_s)`, and it is continuous at the
/// onset (`ΔV = I_sat·(R_on + R_s)`); beyond it the resistor's share falls toward the
/// constant-current limit `2·R_s·I_sat/ΔV`, the device taking the rest. A resistive path never
/// saturates and keeps the linear share at any step.
#[test]
fn series_share_is_linear_below_saturation_and_continuous_at_onset() {
    let (r_on, r_s, i_sat) = (8.0, 56.0, 1.4);
    let path = OutputPath::new(r_on, i_sat);
    let linear = r_s / (r_on + r_s);
    let onset = i_sat * (r_on + r_s);
    assert!((path.series_share(0.5 * onset, r_s) - linear).abs() < 1e-15);
    assert!(!path.saturates(onset, r_s));
    assert!((path.series_share(onset, r_s) - linear).abs() < 1e-15);
    assert!((path.series_share(onset * (1.0 + 1e-9), r_s) - linear).abs() < 1e-8);
    let mut last = linear;
    for step in [100.0, 150.0, 300.0, 1000.0] {
        let share = path.series_share(step, r_s);
        assert!(
            path.saturates(step, r_s) && share < last,
            "{step} V: {share}"
        );
        last = share;
    }
    let far = 1.0e6;
    let limit = 2.0 * r_s * i_sat / far;
    assert!((path.series_share(far, r_s) - limit).abs() < 1e-3 * limit);
    let resistive = OutputPath::resistive(r_on);
    assert!(!resistive.saturates(far, r_s));
    assert_eq!(resistive.series_share(far, r_s), linear);
}

/// The dissipation splits each path's half of the dynamic loss separately, so a stage with a
/// low-resistance discharge path puts less in the device than one with the charge path's
/// resistance on both edges (#1920: HV7355's 3 Ω N-channel was stored but unused).
#[test]
fn dissipation_uses_the_discharge_path() {
    let base = PulserOp {
        drive_hz: 2.0e6,
        duty: 1.0,
        c_load_f: 50e-12,
        v_pp: 60.0,
        scheme: SwitchingScheme::TwoLevel,
        dwell: DwellPattern::default(),
        output: OutputStage::resistive(8.0),
        r_series_ohm: 56.0,
        q_g_c: 0.0,
        v_gate: 0.0,
        q_rr_c: 0.0,
    };
    let split = PulserOp {
        output: OutputStage {
            zero_clamp: None,
            source: OutputPath::resistive(8.0),
            sink: OutputPath::resistive(3.0),
        },
        ..base
    };
    let (a, b) = (pulser_dissipation(&base), pulser_dissipation(&split));
    let expected = a.dynamic_total * 0.5 * (8.0 / 64.0 + 3.0 / 59.0);
    assert!((b.dynamic_device - expected).abs() < 1e-15);
    assert!(b.dynamic_device < a.dynamic_device);
    assert!((b.dynamic_device + b.dynamic_series_r - b.dynamic_total).abs() < 1e-15);
    assert!(!b.current_limited);
    assert!((b.peak_edge_current_a - 60.0 / 59.0).abs() < 1e-15);
}

/// An edge steps `V_pp/(N − 1)`: the whole swing for two levels, half for return-to-zero, a
/// quarter for five levels.
#[test]
fn edge_step_follows_the_level_count() {
    let five = SwitchingScheme::five_level(0.85).expect("valid efficiency");
    assert_eq!(SwitchingScheme::TwoLevel.edge_step(150.0), 150.0);
    assert_eq!(SwitchingScheme::ReturnToZero.edge_step(150.0), 75.0);
    assert_eq!(five.edge_step(150.0), 37.5);
}
