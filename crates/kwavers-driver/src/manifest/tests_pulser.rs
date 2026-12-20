//! #1909 / #1915: the energy budget reads the board's pulser from the catalog — gate charge,
//! gate-drive voltage, on-resistance and supported drive waveforms — instead of taking them as
//! free inputs that may disagree with the part.

use super::tests::four_tile_v2_manifest;
use super::{DriverManifest, EnergyBudgetInputs, EnergyBudgetReport, ResistorPackage};
use crate::{find_pulser, LevelChoice, SwitchingScheme, VoltageDerating};

const R_SERIES: f64 = 56.0;
const C_LOAD: f64 = 50e-12;

fn budget(
    m: &DriverManifest,
    pn: &str,
    drive: LevelChoice,
    voltage_derating: VoltageDerating,
) -> Result<EnergyBudgetReport, String> {
    m.validate_v2_energy_budget(EnergyBudgetInputs {
        c_load_f: C_LOAD,
        pulser: find_pulser(pn).expect("catalogued"),
        r_series_ohm: R_SERIES,
        drive,
        voltage_derating,
        ampacity_headroom_a: 8.0,
        dwell: crate::DwellPattern::default(),
        damping_footprint: ResistorPackage::Smd4527,
    })
}

/// Device dissipation is the dynamic loss's output-stage share plus the gate term
/// `D·f·Q_g·V_gate` (Q·V·f gate-drive loss, see `crate::driver`) plus recovery, and both the
/// output stage and `Q_g·V_gate` are the catalogued part's. The old budget used 20 nC at 5 V and
/// a caller-supplied `R_on` whatever the board carried (the fixtures passed 15 Ω for the 8 Ω
/// HV7355). The share is each path's `OutputPath::series_share` (saturation-aware, checked by
/// hand in `tests_current`), averaged over the charge and discharge edges (#1920).
#[test]
fn energy_budget_device_loss_reads_the_catalogued_pulser() {
    let m = four_tile_v2_manifest();
    let two = LevelChoice::Levels(2);
    let hv = budget(&m, "HV7355K6-G", two, VoltageDerating::NONE).expect("well-sized board");
    let md = budget(&m, "MD1715", two, VoltageDerating::NONE).expect("well-sized board");
    let (hv_ic, md_ic) = (
        find_pulser("HV7355K6-G").expect("catalogued"),
        find_pulser("MD1715").expect("catalogued"),
    );
    let two_level = SwitchingScheme::TwoLevel;
    let stage = |ic: &crate::PulserIc| ic.drive_mode(two_level).expect("two-level").output;
    let (hv_out, md_out) = (stage(hv_ic), stage(md_ic));
    let qv = |ic: &crate::PulserIc| ic.q_g_nc * 1e-9 * ic.v_gate_v;
    for (i, profile) in m.tile_profiles.iter().enumerate() {
        let (d, f, v) = (profile.frame_duty(), m.frequency_hz, profile.vpp_v);
        let dynamic = d * f * C_LOAD * v * v; // two-level: C·V_pp² per cycle
        let device_share = |o: crate::OutputStage| {
            1.0 - 0.5 * (o.source.series_share(v, R_SERIES) + o.sink.series_share(v, R_SERIES))
        };
        let resistor = dynamic * (1.0 - device_share(hv_out));
        assert!((hv.per_tile_resistor_w[i] - resistor).abs() <= 1e-12 * resistor);
        let expected = dynamic * (device_share(md_out) - device_share(hv_out))
            + d * f * (qv(md_ic) - qv(hv_ic));
        let got = md.per_tile_device_total_w[i] - hv.per_tile_device_total_w[i];
        assert!(
            (got - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "tile {i}: {got} vs {expected}"
        );
        assert_eq!(hv.per_tile_mode[i].scheme, two_level);
    }
}

/// HV7355 is a unipolar `0 to +150 V` two-level part (#1909), so a return-to-zero budget for it
/// is refused instead of being evaluated at half the dynamic loss it cannot reach.
#[test]
fn energy_budget_refuses_a_scheme_the_pulser_cannot_drive() {
    let m = four_tile_v2_manifest();
    let err = budget(
        &m,
        "HV7355K6-G",
        LevelChoice::Levels(3),
        VoltageDerating::NONE,
    )
    .expect_err("HV7355 has no return-to-zero drive");
    assert!(err.contains("HV7355K6-G cannot drive"), "{err}");
    // A bipolar part takes it: ±75 V inside ±100 V.
    let rtz = budget(&m, "HV7360", LevelChoice::Levels(3), VoltageDerating::NONE)
        .expect("HV7360 drives return-to-zero");
    assert!(rtz
        .per_tile_mode
        .iter()
        .all(|m| m.scheme == SwitchingScheme::ReturnToZero));
}

/// The article's 150 Vpp uses all of HV7355's 150 V rating; with a 90 % derating the part has
/// 135 V to give and the budget refuses it, while STHVUP32's five-level drive (±75 V of ±90 V)
/// still fits. `LowestLoss` resolves to the part's own catalogued scheme.
#[test]
fn energy_budget_applies_the_voltage_derating() {
    let m = four_tile_v2_manifest();
    let derate = VoltageDerating::new(0.9).expect("in (0, 1]");
    let lowest = LevelChoice::LowestLoss;
    assert!(budget(&m, "HV7355K6-G", lowest, VoltageDerating::NONE).is_ok());
    let err = budget(&m, "HV7355K6-G", lowest, derate).expect_err("135 V < 150 Vpp");
    assert!(err.contains("90 %"), "{err}");
    let st = budget(&m, "STHVUP32", lowest, derate).expect("±75 V within ±90 V");
    let five = find_pulser("STHVUP32")
        .and_then(|ic| ic.scheme(LevelChoice::Levels(5)))
        .expect("catalogued five-level drive");
    assert!(st.per_tile_mode.iter().all(|m| m.scheme == five));
}
