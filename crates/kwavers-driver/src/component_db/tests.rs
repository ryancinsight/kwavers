//! Consolidated tests for the `component_db` slice: catalog completeness, the
//! candidate-comparison ranking, and the per-IC board-area model. Moved verbatim from the flat
//! `src/component_db.rs` `mod tests` block; the one `for p in &pulsers` adapted to `for p in pulsers`
//! for the `&'static [PulserIc]` slice return. `super::*` resolves the slice facade.

use super::*;
use crate::{LevelChoice, SwitchingScheme, VoltageRange};
use aequitas::systems::si::quantities::ElectricPotential;

fn volts(v: f64) -> ElectricPotential {
    ElectricPotential::from_base(v)
}

#[test]
fn hvpulser_db_has_all_active_parts() {
    let pulsers = available_pulsers();
    assert!(pulsers.len() >= 6, "expected at least 6 parts in the DB");
    for p in pulsers {
        assert!(!p.part_number.is_empty());
        assert!(p.channels > 0);
        assert!(p.v_max_v > 0.0);
        assert!(p.r_on_ohm > 0.0);
        assert!(!p.package.is_empty());
    }
}

#[test]
fn compare_pulsers_filters_voltage_insufficient() {
    // Only parts rated ≥ 200 V survive a 200 V requirement.
    let results = compare_pulsers(64, 200.0, 2.0, 0.5, 50.0);
    for r in &results {
        assert!(
            r.part_number != "STHVUP32",
            "STHVUP32 is 100V max, should be excluded at 200V"
        );
        assert!(
            r.part_number != "STHV748S",
            "STHV748S is 90V max, should be excluded at 200V"
        );
        assert!(
            r.part_number != "HV7360",
            "HV7360 is 100V max, should be excluded at 200V"
        );
    }
    assert!(!results.is_empty(), "at least MAX14815 and MD1715 survive");
}

#[test]
fn compare_pulsers_scores_sthvup32_highly_for_96ch_100v() {
    let results = compare_pulsers(96, 100.0, 2.0, 0.5, 50.0);
    assert!(!results.is_empty());
    let top = &results[0];
    assert_eq!(
        top.part_number, "STHVUP32",
        "STHVUP32 should rank first for 96ch × 100V: 3 chips, integrated beamforming"
    );
}

#[test]
fn board_area_scales_with_channel_count() {
    let pulsers = available_pulsers();
    let hv7355 = pulsers
        .iter()
        .find(|p| p.part_number == "HV7355K6-G")
        .unwrap();
    let sthvup32 = pulsers
        .iter()
        .find(|p| p.part_number == "STHVUP32")
        .unwrap();

    let area_7355 = board_area_per_n_channels_mm2(hv7355, 96);
    let area_st = board_area_per_n_channels_mm2(sthvup32, 96);

    assert!(
            area_st < area_7355 * 0.6,
            "STHVUP32 (3× BGA) should use less board area than 12× QFN: ST={area_st:.0}, 7355={area_7355:.0}"
        );
}

#[test]
fn cost_is_per_channel_proportional() {
    let results = compare_pulsers(8, 90.0, 2.0, 0.5, 50.0);
    // 8 channels at 90V: HV7355 (2 units) and STHV748S (2 units) compete.
    // STHV748S is cheaper per-channel ($2.80 vs $4.50), so its total should be less.
    let hv7355 = results.iter().find(|r| r.part_number == "HV7355K6-G");
    let st748 = results.iter().find(|r| r.part_number == "STHV748S");
    if let (Some(hv), Some(st)) = (hv7355, st748) {
        assert!(
            st.total_cost_usd < hv.total_cost_usd,
            "STHV748S should cost less at 8ch×90V: ST=${:.0}, HV=${:.0}",
            st.total_cost_usd,
            hv.total_cost_usd
        );
    }
}

#[test]
fn max14815_offers_tr_switch_and_5level() {
    let pulsers = available_pulsers();
    let max15 = pulsers
        .iter()
        .find(|p| p.part_number == "MAX14815")
        .unwrap();
    assert!(max15.tr_switch, "MAX14815 has integrated T/R switch");
    assert_eq!(max15.max_levels(), 5);
    // The catalog entry is 8 * 4096 bytes; `is_some` would also hold for a
    // zero or defaulted figure, which the comparison score then ranks on.
    assert_eq!(max15.beamforming_mem, Some(8 * 4096));
}

#[test]
fn pulser_comparison_score_prefers_integrated_beamforming() {
    let results = compare_pulsers(32, 100.0, 2.0, 0.5, 50.0);
    let Some(top) = results.first() else {
        panic!("no valid pulser for 32ch×100V");
    };
    assert!(
        top.beamformer_integrated,
        "32ch×100V should recommend STHVUP32 (single IC with beamforming), got {}",
        top.part_number
    );
}

/// #1875: the comparison evaluates each IC with its own level count. STHVUP32 drives 5 levels with
/// charge recycling and STHV748S return-to-zero, so their dynamic losses are not the 2-level
/// `C·V_pp²` figure (stepwise charging, Svensson & Koller 1994).
#[test]
fn compare_pulsers_uses_each_ics_own_levels() {
    let (c, v, f, duty) = (50e-12, 90.0, 2.0e6, 0.5);
    let results = compare_pulsers(8, v, 2.0, duty, 50.0);
    let two_level = crate::dynamic_switching_loss_w(c, v, f, duty, 2, 0.0);
    let st748 = results
        .iter()
        .find(|r| r.part_number == "STHV748S")
        .expect("STHV748S is viable at 90 V");
    let ic = available_pulsers()
        .iter()
        .find(|p| p.part_number == "STHV748S")
        .expect("catalogued");
    let per_ch = st748.total_dissipation_w / (st748.ics_required * ic.channels) as f64;
    let gate_rr = duty * f * (ic.q_g_nc * 1e-9 * ic.v_gate_v + 5e-9 * v);
    let frac = ic.r_on_ohm / (ic.r_on_ohm + 56.0);
    let rtz = crate::dynamic_switching_loss_w(c, v, f, duty, 3, 0.0);
    assert!((rtz - 0.5 * two_level).abs() < 1e-15);
    assert!(
        (per_ch - (rtz * frac + gate_rr)).abs() < 1e-12,
        "STHV748S evaluated as return-to-zero: {per_ch} vs {}",
        rtz * frac + gate_rr
    );
}

/// #1875: each IC's schemes follow its datasheet. HV7355 is unipolar `0 → +150 V` (two levels
/// only, Microchip DS20005896A); HV7360 is two- or three-level; STHVUP32 / STHV748S / MAX14815 /
/// MD1715 reach five levels, and the defaults are each part's lowest-loss scheme.
#[test]
fn catalogued_schemes_and_defaults_follow_the_datasheets() {
    let ic = |pn: &str| find_pulser(pn).expect("catalogued");
    assert_eq!(ic("HV7355K6-G").schemes, &[SwitchingScheme::TwoLevel]);
    assert_eq!(
        ic("HV7355K6-G").default_scheme(),
        Some(SwitchingScheme::TwoLevel)
    );
    assert_eq!(ic("HV7360").max_levels(), 3);
    assert_eq!(
        ic("HV7360").default_scheme(),
        Some(SwitchingScheme::ReturnToZero)
    );
    for pn in ["STHVUP32", "MAX14815", "STHV748S", "MD1715"] {
        assert_eq!(ic(pn).max_levels(), 5, "{pn} is five-level");
    }
    assert_eq!(
        ic("STHVUP32").default_scheme(),
        SwitchingScheme::five_level(0.85)
    );
    // STHV748S's five levels recycle nothing here, so the tie goes to return-to-zero.
    assert_eq!(
        ic("STHV748S").default_scheme(),
        Some(SwitchingScheme::ReturnToZero)
    );
    assert_eq!(ic("HV7355K6-G").scheme(LevelChoice::Levels(3)), None);
    // `typical_cr_efficiency` reads the catalog and keeps its figures.
    assert_eq!(crate::typical_cr_efficiency("STHVUP32"), 0.85);
    assert_eq!(crate::typical_cr_efficiency("MD1715"), 0.70);
    assert_eq!(crate::typical_cr_efficiency("STHV748S"), 0.0);
    assert_eq!(crate::typical_cr_efficiency("unknown"), 0.0);
    assert!(ic("MAX14815").charge_recycling() && !ic("HV7355K6-G").charge_recycling());
}

/// #1875: a design can fix the level count; parts that cannot drive it drop out, and forcing two
/// levels reproduces the old direct-switching figures, which overstate every bipolar part's loss.
#[test]
fn compare_pulsers_at_levels_selects_per_design() {
    let at = |l| compare_pulsers_at_levels(8, 90.0, 2.0, 0.5, 50.0, l);
    let five = at(LevelChoice::Levels(5));
    assert!(five.iter().all(|r| r.scheme.n_levels() == 5));
    assert!(five
        .iter()
        .all(|r| r.part_number != "HV7355K6-G" && r.part_number != "HV7360"));
    let two = at(LevelChoice::Levels(2));
    let own = compare_pulsers(8, 90.0, 2.0, 0.5, 50.0);
    for r in &own {
        let ic = find_pulser(r.part_number).expect("catalogued");
        assert_eq!(Some(r.scheme), ic.default_scheme());
        let r2 = two
            .iter()
            .find(|x| x.part_number == r.part_number)
            .expect("every part drives two levels");
        if r.scheme == SwitchingScheme::TwoLevel {
            assert_eq!(r.total_dissipation_w, r2.total_dissipation_w);
        } else {
            assert!(
                r.total_dissipation_w < r2.total_dissipation_w,
                "{}",
                r.part_number
            );
        }
    }
}

/// #1909: the rails, not one number, decide which waveform fits. A unipolar part takes its full
/// span two-level and no ground-symmetric drive; a bipolar part takes `2·min(V+, |V−|)` symmetric
/// and its full span two-level, centred on ground.
#[test]
fn voltage_range_places_each_waveform_in_the_rails() {
    let five = SwitchingScheme::five_level(0.85).expect("valid");
    let uni = VoltageRange::unipolar(volts(150.0));
    let bi = VoltageRange::bipolar(volts(100.0));
    assert_eq!(uni.peak_to_peak(), volts(150.0));
    assert_eq!(bi.peak_to_peak(), volts(200.0));
    assert_eq!((uni.rail_count(), bi.rail_count()), (1, 2));
    let two = uni
        .excursion(SwitchingScheme::TwoLevel, volts(150.0))
        .expect("fits");
    assert_eq!((two.negative(), two.positive()), (volts(0.0), volts(150.0)));
    assert_eq!(
        uni.excursion(SwitchingScheme::ReturnToZero, volts(1.0)),
        None
    );
    assert_eq!(uni.excursion(SwitchingScheme::TwoLevel, volts(150.5)), None);
    let sym = bi.excursion(five, volts(150.0)).expect("fits");
    assert_eq!(
        (sym.negative(), sym.positive()),
        (volts(-75.0), volts(75.0))
    );
    assert_eq!(bi.max_swing(five), volts(200.0));
    assert_eq!(bi.excursion(five, volts(201.0)), None);
    assert_eq!(bi.excursion(five, volts(-1.0)), None);
    assert_eq!(bi.excursion(five, volts(f64::NAN)), None);
    let asym = VoltageRange::new(volts(100.0), volts(-50.0)).expect("valid rails");
    assert_eq!(asym.max_swing(five), volts(100.0));
    let placed = asym
        .excursion(SwitchingScheme::TwoLevel, volts(120.0))
        .expect("fits two-level");
    assert_eq!(
        (placed.negative(), placed.positive()),
        (volts(-50.0), volts(70.0))
    );
    assert!(asym.contains(placed) && !bi.contains(uni));
    assert_eq!(VoltageRange::new(volts(-1.0), volts(0.0)), None);
    assert_eq!(VoltageRange::new(volts(1.0), volts(f64::INFINITY)), None);
}
