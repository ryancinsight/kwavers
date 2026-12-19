//! #1909: the energy budget reads the board's pulser from the catalog instead of a hard-coded
//! HV7355 gate charge.

use super::tests::four_tile_v2_manifest;
use super::{EnergyBudgetInputs, ResistorPackage};
use crate::{find_pulser, SwitchingScheme};

/// Swapping the catalogued pulser changes only the gate term `D·f·Q_g·V_gate` (Q·V·f gate-drive
/// loss, see `crate::driver`) of each tile's device dissipation, by the two parts' catalog
/// figures; the old budget used 20 nC at 5 V whatever the board carried.
#[test]
fn energy_budget_gate_loss_reads_the_catalogued_pulser() {
    let m = four_tile_v2_manifest();
    let budget = |pn: &str| {
        m.validate_v2_energy_budget(EnergyBudgetInputs {
            c_load_f: 50e-12,
            pulser: find_pulser(pn).expect("catalogued"),
            r_on_ohm: 8.0,
            r_series_ohm: 56.0,
            drive_scheme: SwitchingScheme::TwoLevel,
            ampacity_headroom_a: 8.0,
            damping_footprint: ResistorPackage::Smd4527,
        })
        .expect("well-sized board")
    };
    let (hv, md) = (budget("HV7355K6-G"), budget("MD1715"));
    let qv = |pn: &str| {
        let ic = find_pulser(pn).expect("catalogued");
        ic.q_g_nc * 1e-9 * ic.v_gate_v
    };
    let dqv = qv("MD1715") - qv("HV7355K6-G");
    assert!(dqv > 0.0);
    for (i, profile) in m.tile_profiles.iter().enumerate() {
        let expected = profile.frame_duty() * m.frequency_hz * dqv;
        let got = md.per_tile_device_total_w[i] - hv.per_tile_device_total_w[i];
        assert!(
            (got - expected).abs() <= 1e-12 * expected.max(1.0),
            "tile {i}: {got} vs {expected}"
        );
        assert_eq!(md.per_tile_resistor_w[i], hv.per_tile_resistor_w[i]);
    }
}
