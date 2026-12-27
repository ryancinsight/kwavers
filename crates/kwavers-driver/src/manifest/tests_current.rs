//! #1920: the energy budget checks each edge's load current against the pulser's per-mode
//! current figure and splits the dynamic loss with a saturation-aware model, through the charge
//! (source) and discharge (sink) paths separately.

use super::tests::four_tile_v2_manifest;
use super::{DriverManifest, EnergyBudgetInputs, EnergyBudgetReport, ResistorPackage};
use crate::{find_pulser, LevelChoice, VoltageDerating};

const R_SERIES: f64 = 56.0;
const C_LOAD: f64 = 50e-12;

fn inputs(pn: &str) -> EnergyBudgetInputs {
    EnergyBudgetInputs {
        c_load_f: C_LOAD,
        pulser: find_pulser(pn).expect("catalogued"),
        r_series_ohm: R_SERIES,
        drive: LevelChoice::LowestLoss,
        voltage_derating: VoltageDerating::NONE,
        ampacity_headroom_a: 8.0,
        dwell: crate::DwellPattern::default(),
        damping_footprint: ResistorPackage::Smd4527,
    }
}

fn budget(m: &DriverManifest, pn: &str) -> Result<EnergyBudgetReport, String> {
    m.validate_v2_energy_budget(inputs(pn))
}

/// Share of one edge's `½·C·ΔV²` loss taken by `R_series` when the switch delivers at most
/// `i_sat` and has on-resistance `r_on` below it (hand derivation, independent of the crate):
/// the load charges at the constant current `i_sat` until the remaining step falls to
/// `v₁ = i_sat·(r_on + R_series)`, then exponentially through `r_on + R_series`. The resistor
/// takes `i_sat·R_series·C·(ΔV − v₁)` in the first phase and `½·C·v₁²·R_series/(r_on +
/// R_series)` in the second, i.e. `R_series·i_sat·(2ΔV − v₁)/ΔV²` of the edge loss.
fn series_share(step: f64, r_on: f64, i_sat: f64) -> f64 {
    let r = r_on + R_SERIES;
    if step / r <= i_sat {
        R_SERIES / r
    } else {
        R_SERIES * i_sat * (2.0 * step - i_sat * r) / (step * step)
    }
}

/// HV7355 at 150 Vpp through 56 Ω asks 150/(8 + 56) = 2.34 A of its P-channel and
/// 150/(3 + 56) = 2.54 A of its N-channel, above their guaranteed 1.4 A and 1.5 A saturation
/// currents (Microchip HV7355 data sheet, P- and N-channel "Output saturation current", MC = 1).
/// The outputs current-limit, so the device carries far more than the `R_on/(R_on + R_series)`
/// share of the dynamic loss the old split charged it with: the resistor takes 76 % of it, not
/// 87.5 %.
#[test]
fn hv7355_150vpp_resistor_share_is_saturation_aware() {
    let m = four_tile_v2_manifest();
    let hv = budget(&m, "HV7355K6-G").expect("150 Vpp fits 0 to +150 V");
    for (i, profile) in m.tile_profiles.iter().enumerate() {
        let (d, f, v) = (profile.frame_duty(), m.frequency_hz, profile.vpp_v);
        let dynamic = d * f * C_LOAD * v * v; // two-level: C·V_pp² per cycle
                                              // Half the dynamic loss is dissipated on rising edges (P-channel, 8 Ω, 1.4 A min.), half
                                              // on falling edges (N-channel, 3 Ω, 1.5 A min.).
        let share = 0.5 * (series_share(v, 8.0, 1.4) + series_share(v, 3.0, 1.5));
        assert!((share - 0.761_364).abs() < 1e-6, "{share}");
        let resistor = dynamic * share;
        assert!(
            (hv.per_tile_resistor_w[i] - resistor).abs() <= 1e-12 * resistor,
            "tile {i}: {} vs {resistor}",
            hv.per_tile_resistor_w[i]
        );
    }
}

/// The same HV7355 board is flagged: every tile's edges ask 150/(3 + 56) = 2.54 A of the N-channel
/// (2.34 A of the P-channel), above the pulse mode's guaranteed 1.5 A / 1.4 A. HV7360's
/// "±2.5A Source and Sink Minimum Pulse Current" covers the 150/(6 + 56) = 2.42 A its
/// two-level edges ask, so it is not.
#[test]
fn energy_budget_flags_a_current_limited_pulser() {
    let m = four_tile_v2_manifest();
    let hv = budget(&m, "HV7355K6-G").expect("150 Vpp fits 0 to +150 V");
    for i in 0..4 {
        assert!(hv.per_tile_current_limited[i], "tile {i}");
        let edge = hv.per_tile_peak_edge_current_a[i];
        assert!((edge - 150.0 / 59.0).abs() < 1e-12, "tile {i}: {edge}");
        assert_eq!(
            hv.per_tile_mode[i].current_rating,
            crate::CurrentRating::GuaranteedMinimum
        );
    }
    let hv7360 = m
        .validate_v2_energy_budget(EnergyBudgetInputs {
            drive: LevelChoice::Levels(2),
            ..inputs("HV7360")
        })
        .expect("150 Vpp fits ±100 V");
    assert!(hv7360.per_tile_current_limited.iter().all(|&l| !l));
    assert!(hv7360
        .per_tile_peak_edge_current_a
        .iter()
        .all(|&i| (i - 150.0 / 62.0).abs() < 1e-12));
}

/// The article-class HV7355 board is current-limited but its edges settle: the slower
/// (P-channel) edge takes about 15 ns of the 250 ns half period at 2 MHz, and the report carries
/// both times.
#[test]
fn current_limited_edges_that_settle_are_reported_not_refused() {
    let m = four_tile_v2_manifest();
    let hv = budget(&m, "HV7355K6-G").expect("edges settle at 50 pF");
    for i in 0..4 {
        assert!(hv.per_tile_current_limited[i], "tile {i}");
        assert_eq!(hv.per_tile_step_time_s[i], 0.5 / m.frequency_hz);
        let edge = hv.per_tile_edge_time_s[i];
        assert!(edge > 10e-9 && edge < 20e-9, "tile {i}: {edge}");
    }
}

/// A 3 nF load through 2 Ω: HV7355's P-channel slews at 1.4 A for
/// `C·ΔV/I = 3 nF·(150 − 14)/1.4 = 291 ns`, past the 250 ns half period at 2 MHz, so the load
/// never reaches the rail and the board is refused rather than reported with a `½·C·ΔV²` loss it
/// does not dissipate.
#[test]
fn energy_budget_refuses_an_edge_that_cannot_settle() {
    let m = four_tile_v2_manifest();
    let err = m
        .validate_v2_energy_budget(EnergyBudgetInputs {
            c_load_f: 3e-9,
            r_series_ohm: 2.0,
            ampacity_headroom_a: 1.0e3,
            ..inputs("HV7355K6-G")
        })
        .expect_err("a 291 ns slew cannot finish in a 250 ns step");
    assert!(err.contains("settle") && err.contains("tile 0"), "{err}");
}

#[test]
fn waveform_controls_budget_settlement_and_rejects_incompatible_inputs() {
    use crate::{DwellPattern, StaircaseAngles};
    let mut board = four_tile_v2_manifest();
    let mut input = EnergyBudgetInputs {
        drive: LevelChoice::Levels(3),
        r_series_ohm: 426.0,
        ..inputs("HV7360")
    };
    // 433 Ω × 50 pF × ln(100) = 99.7 ns. Unity leaves 83 ns at zero.
    let error = board
        .validate_v2_energy_budget(input)
        .expect_err("too slow");
    assert!(error.contains("settle"));
    let quarter = StaircaseAngles::return_to_zero(std::f64::consts::FRAC_PI_2).expect("90°");
    for dwell in [
        DwellPattern::EqualDwell,
        DwellPattern::Angles(quarter),
        DwellPattern::ModulatedSine(std::f64::consts::FRAC_1_SQRT_2),
    ] {
        input.dwell = dwell;
        let report = board.validate_v2_energy_budget(input).expect("125 ns");
        for t in report.per_tile_step_time_s {
            assert!((t - 125e-9).abs() < 1e-18);
        }
    }
    for dwell in [
        DwellPattern::ModulatedSine(0.5),
        DwellPattern::Angles(StaircaseAngles::new(&[0.2, 0.4]).expect("two angles")),
    ] {
        input.dwell = dwell;
        let error = board.validate_v2_energy_budget(input).expect_err("invalid");
        assert!(error.contains("invalid dwell") && error.contains("tile 0"));
    }
    input.dwell = DwellPattern::EqualDwell;
    board.tile_profiles[2].prf_hz = f64::NAN;
    assert!(board.validate_v2_energy_budget(input).is_err());
}

#[test]
fn electra_linear_edge_network_predicts_resistor_margin() {
    use aequitas_014::systems::si::quantities::{
        ElectricConductance, ElectricCurrent, ElectricPotential,
    };
    use electra_network::{sweep, RelaxationRow};

    // Solve the junction between switch and damping resistor for each
    // 75 V step. The initial voltage division persists through the RC tail.
    let mut resistor_j = 0.0;
    for resistance in [7.0, 6.0, 7.0, 6.0] {
        let mut volts = [ElectricPotential::default()];
        let row = RelaxationRow {
            node: 0,
            diagonal: ElectricConductance::from_base(1.0 / resistance + 1.0 / 56.0),
            source: ElectricCurrent::from_base(75.0 / resistance),
            neighbours: std::iter::empty::<(usize, ElectricConductance)>(),
        };
        sweep(&mut volts, [row]);
        resistor_j += 0.5 * C_LOAD * 75.0 * volts[0].into_base();
    }
    let board = four_tile_v2_manifest();
    let report = board
        .validate_v2_energy_budget(EnergyBudgetInputs {
            drive: LevelChoice::Levels(3),
            damping_footprint: ResistorPackage::Smd2512,
            ..inputs("HV7360")
        })
        .expect("settled");
    for (i, profile) in board.tile_profiles.iter().enumerate() {
        let rate = board.frequency_hz * profile.frame_duty();
        let watts = resistor_j * rate;
        let total = (2.0 * C_LOAD * 75.0 * 75.0 + 15e-9 * 5.0 + 5e-9 * 150.0) * rate;
        assert!((report.per_tile_resistor_margin_w[i] - (1.0 - watts)).abs() < 1e-12);
        assert!((report.per_tile_device_total_w[i] + watts - total).abs() < 1e-12);
    }
}

/// Numerically integrate resistor energy as R·I dq, including the saturated
/// part of the edge. Repeated and changing swings exercise both cache paths.
#[test]
fn clamped_budget_matches_charge_quadrature_across_tile_voltages() {
    let mut board = four_tile_v2_manifest();
    for (profile, voltage) in board.tile_profiles.iter_mut().zip([150., 150., 40., 150.]) {
        profile.vpp_v = voltage;
    }
    let report = board
        .validate_v2_energy_budget(EnergyBudgetInputs {
            drive: LevelChoice::Levels(3),
            damping_footprint: ResistorPackage::Smd2512,
            ..inputs("STHVUP32")
        })
        .expect("settled");
    for (tile, profile) in board.tile_profiles.iter().enumerate() {
        let dv = profile.vpp_v / 2.0 / 8192.0;
        let mut energy = 0.0;
        for (r, limit) in [(5., 0.8), (23., 0.64), (4., 0.8), (23., 0.64)] {
            for bin in 0..8192 {
                let remaining = (f64::from(bin) + 0.5) * dv;
                let current = (remaining / (r + R_SERIES)).min(limit);
                energy += R_SERIES * current * C_LOAD * dv;
            }
        }
        let rate = profile.frame_duty() * board.frequency_hz;
        let resistor = energy * rate;
        let v = profile.vpp_v;
        let total = (0.5 * C_LOAD * v * v + 35e-9 * 3.3 + 5e-9 * v) * rate;
        assert!((report.per_tile_resistor_margin_w[tile] - (1.0 - resistor)).abs() < 1e-8);
        assert!((report.per_tile_device_total_w[tile] - (total - resistor)).abs() < 1e-8);
    }
}
