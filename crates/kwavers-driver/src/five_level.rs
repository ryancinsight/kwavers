//! 5-level pulser efficiency model with charge-recycling.
//!
//! # Background
//!
//! Charging or discharging the load capacitance `C₀` by a step `ΔV` through a
//! switch dissipates `½·C₀·ΔV²`, whatever the switch resistance. Per drive
//! cycle of peak-to-peak swing `V_pp` (#1320):
//!
//! - 2-level (direct `+V → −V → +V` switching, or `0 → V_pp → 0`): two steps
//!   of `V_pp`, `E₂ = C₀·V_pp²`.
//! - 3-level return-to-zero (`0 → +V → 0 → −V → 0`, `V_pp = 2V`): four steps of
//!   `V_pp/2`, `E₃ = C₀·V_pp²/2`. The ground level absorbs and returns charge
//!   at no cost, so this halving needs no recycling hardware.
//! - N-level (`N − 1` equal steps per swing): `E_N = C₀·V_pp²/(N − 1)`
//!   (stepwise charging; Svensson & Koller 1994, "Driving a capacitive load
//!   without dissipating fCV²", Proc. IEEE Symp. Low Power Electronics).
//!
//! A 5-level pulser (e.g., STHVUP32, MAX14815) reaches `E₅ = E₃/2` only if its
//! intermediate rails recycle the charge they absorb. The charge-recycling
//! efficiency `η_cr` scales that saving: with 3-level drive as the reference,
//! `E_N = E₃·(1 − η_cr·(1 − 2/(N − 1)))`, so ideal 5-level drive halves the
//! 3-level loss (a 4× reduction relative to 2-level drive, not to 3-level).
//!
//! # Evidence tier
//!
//! Closed-form circuit physics (charge-redistribution loss model), verified by
//! energy accounting: `E_N = E₂/(N − 1)` for full charge-recycling.
//! Value-semantic unit tests against hand-computed references.

use crate::driver::SwitchingScheme;
use aequitas_014::systems::si::quantities::{
    Capacitance, Dimensionless, ElectricPotential, Frequency, Power,
};
use electra_circuit::ultrasound as tx;

/// Dynamic (charge/discharge) loss (W) of an `n_levels`-level drive swinging a
/// capacitive load `c_load_f` through `v_pp` peak to peak:
///
/// ```text
/// P = duty·f·C·V_pp² · k(N, η_cr)
/// k(2)   = 1                        direct ±V switching: two V_pp edges/cycle
/// k(3)   = 1/2                      return-to-zero 0→+V→0→−V→0: four V_pp/2 edges
/// k(N≥4) = ½·(1 − η_cr·(1 − 2/(N−1)))
/// ```
///
/// Each edge `ΔV` dissipates `½·C·ΔV²` whatever the switch resistance, so
/// `N − 1` equal steps per swing give `C·V_pp²/(N − 1)` per cycle when every
/// intermediate rail returns the charge it absorbs (stepwise charging;
/// Svensson & Koller 1994, "Driving a capacitive load without dissipating
/// fCV²", Proc. IEEE Symp. Low Power Electronics).
/// The ground rail of a 3-level drive does that for free; the extra rails of
/// a 4+-level drive only do it through charge-recycling hardware of
/// efficiency `cr_efficiency` (0 = none, 1 = ideal), which is ignored for
/// `N ≤ 3`. `n_levels < 2` is not a drive and returns `NaN`.
#[must_use]
pub fn dynamic_switching_loss_w(
    c_load_f: f64,
    v_pp: f64,
    freq_hz: f64,
    duty: f64,
    n_levels: usize,
    cr_efficiency: f64,
) -> f64 {
    tx::dynamic_switching_loss(
        Capacitance::from_base(c_load_f),
        ElectricPotential::from_base(v_pp),
        Frequency::from_base(freq_hz),
        Dimensionless::from_base(duty),
        n_levels,
        Dimensionless::from_base(cr_efficiency),
    )
    .into_base()
}

/// Dynamic loss (W) for an N-level pulser with charge recycling, relative to
/// the 3-level return-to-zero loss `p_3lv`
/// (`dynamic_switching_loss_w(.., 3, _)`): `p_3lv · k(N, η_cr)/k(3)`.
///
/// Perfect recycling gives the stepwise-charging limit `2·p_3lv/(N − 1)`, no
/// recycling stays at `p_3lv`, a 2-level drive dissipates `2·p_3lv`, and
/// `n_levels < 2` returns `NaN`.
///
/// # Arguments
/// * `p_3lv` — reference 3-level return-to-zero dynamic loss (W).
/// * `n_levels` — number of output voltage levels (e.g., 5).
/// * `cr_efficiency` — charge-recycling efficiency, 0 = none, 1 = perfect.
#[must_use]
pub fn nlevel_dynamic_loss_w(p_3lv: f64, n_levels: usize, cr_efficiency: f64) -> f64 {
    tx::nlevel_dynamic_loss(
        Power::from_base(p_3lv),
        n_levels,
        Dimensionless::from_base(cr_efficiency),
    )
    .into_base()
}

/// Power saving (W) from using N-level drive instead of 3-level.
#[must_use]
pub fn nlevel_power_saving_w(p_3lv: f64, n_levels: usize, cr_efficiency: f64) -> f64 {
    tx::nlevel_power_saving(
        Power::from_base(p_3lv),
        n_levels,
        Dimensionless::from_base(cr_efficiency),
    )
    .into_base()
}

/// Efficiency gain: ratio of matched vs direct-drive efficiency for
/// N-level pulsers. The N-level provides additional benefit on top of
/// a matching network — it reduces the reactive power that the matching
/// network must handle.
#[must_use]
pub fn nlevel_efficiency(
    p_acoustic_w: f64,
    p_3lv_dynamic_w: f64,
    n_levels: usize,
    cr_efficiency: f64,
) -> f64 {
    tx::nlevel_efficiency(
        Power::from_base(p_acoustic_w),
        Power::from_base(p_3lv_dynamic_w),
        n_levels,
        Dimensionless::from_base(cr_efficiency),
    )
    .into_base()
}

/// Charge-recycling efficiency of a catalogued part's multi-level drive, read from its
/// [`crate::PulserIc::schemes`] (the one source): STHVUP32 / MAX14815 ~0.85, MD1715 ~0.70,
/// 0.0 for parts without recycling (HV7355, STHV748S, HV7360) and for unknown part numbers.
#[must_use]
pub fn typical_cr_efficiency(part_number: &str) -> f64 {
    crate::component_db::find_pulser(part_number).map_or(0.0, |ic| {
        ic.schemes().map(|s| s.cr_efficiency()).fold(0.0, f64::max)
    })
}

/// Energy per cycle (J) for an N-level pulser driving load `C_load` with
/// peak-to-peak voltage `V_pp`, given charge-recycling efficiency
/// ([`dynamic_switching_loss_w`] over one cycle).
#[must_use]
pub fn nlevel_energy_per_cycle_j(
    c_load_f: f64,
    v_pp: f64,
    n_levels: usize,
    cr_efficiency: f64,
) -> f64 {
    tx::nlevel_energy_per_cycle(
        Capacitance::from_base(c_load_f),
        ElectricPotential::from_base(v_pp),
        n_levels,
        Dimensionless::from_base(cr_efficiency),
    )
    .into_base()
}

/// Count of non-supply rails required for an N-level topology, with GND counted as one rail.
///
/// For 3-level return-to-zero (`+VPP / 0 / −VPP`) the only non-supply rail is GND, so this
/// returns 1 — not 0. For 5-level it returns 2 (GND plus one mid-supply level). Higher
/// levels scale as `n_levels − 2`. Use `nlevel_rails(n) − nlevel_rails(3)` to obtain the
/// incremental rail count an N-level driver requires beyond a 3-level baseline.
#[must_use]
pub fn nlevel_rails(n_levels: usize) -> usize {
    tx::nlevel_rails(n_levels)
}

/// Summary comparison of 3-level return-to-zero vs 5-level drive.
#[derive(Debug, Clone, Copy)]
pub struct LevelComparison {
    /// The drive waveform compared, as the catalog defines it (#1915).
    pub scheme: SwitchingScheme,
    /// Number of output voltage levels for this drive topology.
    pub n_levels: usize,
    /// Charge-recycling efficiency improvement over 3-level (fractional).
    pub cr_efficiency: f64,
    /// Total switching-loss power dissipation at the operating point (W).
    pub dynamic_loss_w: f64,
    /// Power saved relative to the 3-level reference (W).
    pub power_saving_w: f64,
    /// Overall drive efficiency as a fraction (0–1).
    pub efficiency: f64,
    /// Number of additional supply rails required beyond the main HV bus.
    pub additional_rails: usize,
}

/// Compare drive topologies for the given operating point: 3-level return-to-zero, the
/// integrated-recycling five-level drive of STHVUP32 / MAX14815, and MD1715's external-FET
/// five-level drive. The schemes are the catalog's own constants and each loss is
/// [`SwitchingScheme::dynamic_loss_w`], so the comparison cannot drift from the catalog (#1915).
#[must_use]
pub fn compare_drive_topologies(
    c_load_f: f64,
    v_pp: f64,
    freq_hz: f64,
    duty: f64,
    p_acoustic_w: f64,
) -> [LevelComparison; 3] {
    let rows = tx::compare_drive_topologies(
        Capacitance::from_base(c_load_f),
        ElectricPotential::from_base(v_pp),
        Frequency::from_base(freq_hz),
        Dimensionless::from_base(duty),
        Power::from_base(p_acoustic_w),
    );
    let schemes = [
        SwitchingScheme::ReturnToZero,
        crate::component_db::FIVE_LEVEL_INTEGRATED,
        crate::component_db::FIVE_LEVEL_EXTERNAL_FET,
    ];
    std::array::from_fn(|i| {
        let row = rows[i];
        let scheme = schemes[i];
        debug_assert_eq!(row.n_levels, scheme.n_levels());
        debug_assert_eq!(row.cr_efficiency.into_base(), scheme.cr_efficiency());
        LevelComparison {
            scheme,
            n_levels: row.n_levels,
            cr_efficiency: row.cr_efficiency.into_base(),
            dynamic_loss_w: row.dynamic_loss.into_base(),
            power_saving_w: row.power_saving.into_base(),
            efficiency: row.efficiency.into_base(),
            additional_rails: row.additional_rails,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #1320: counting ½·C·ΔV² per edge, 2-level drive dissipates C·V_pp²,
    /// 3-level C·V_pp²/2 and ideal 5-level C·V_pp²/4 per cycle. At 50 pF,
    /// 150 V, 2 MHz CW that is 2.25 W, 1.125 W and 0.5625 W, so perfect
    /// recycling halves the 3-level loss (the old model claimed 4×).
    #[test]
    fn five_level_halves_three_level_loss_under_perfect_recycling() {
        let (c, v, f) = (50.0e-12_f64, 150.0_f64, 2.0e6_f64);
        let edge = |dv: f64| 0.5 * c * dv * dv * f;
        let p2 = 2.0 * edge(v);
        let p3_edges = 4.0 * edge(v / 2.0);
        let p5_edges = 8.0 * edge(v / 4.0);
        let p3 = dynamic_switching_loss_w(c, v, f, 1.0, 3, 0.85);
        assert!((p3 - p3_edges).abs() < 1e-12 && (p3 - 1.125).abs() < 1e-9);
        assert!((dynamic_switching_loss_w(c, v, f, 1.0, 2, 0.85) - p2).abs() < 1e-12);
        assert!((dynamic_switching_loss_w(c, v, f, 1.0, 5, 1.0) - p5_edges).abs() < 1e-12);
        assert!((nlevel_dynamic_loss_w(p3, 2, 0.85) - p2).abs() < 1e-12);
        assert!((nlevel_dynamic_loss_w(p3, 3, 0.85) - p3).abs() < 1e-12);
        let p5_perfect = nlevel_dynamic_loss_w(p3, 5, 1.0);
        assert!((p5_perfect - p5_edges).abs() < 1e-12);
        assert!((nlevel_power_saving_w(p3, 5, 1.0) / p3 - 0.5).abs() < 1e-12);
        // No recycling: same as 3-level.
        assert!((nlevel_dynamic_loss_w(p3, 5, 0.0) - p3).abs() < 1e-12);
    }

    /// #1846: fewer than two levels is not a drive; the old relative model
    /// silently returned the 2-level loss for N = 0 and N = 1.
    #[test]
    fn fewer_than_two_levels_is_refused() {
        for n in [0, 1] {
            assert!(dynamic_switching_loss_w(50e-12, 150.0, 2e6, 1.0, n, 0.0).is_nan());
            assert!(nlevel_dynamic_loss_w(1.0, n, 0.0).is_nan());
        }
    }

    #[test]
    fn typical_cr_for_sthvup32_is_85_percent() {
        assert!((typical_cr_efficiency("STHVUP32") - 0.85).abs() < 1e-6);
        assert!((typical_cr_efficiency("MAX14815") - 0.85).abs() < 1e-6);
        assert_eq!(typical_cr_efficiency("HV7355K6-G"), 0.0);
        assert_eq!(typical_cr_efficiency("STHV748S"), 0.0);
    }

    /// 50 mW acoustic against the 1.125 W 3-level loss at 50 pF, 150 V, 2 MHz.
    /// With 85% recycling the 5-level loss is 1.125·(1 − 0.85·½) = 0.647 W,
    /// a 1.7× efficiency gain (the old 3×-overstated saving claimed > 2×).
    #[test]
    fn five_level_improves_driver_efficiency() {
        let p3 = dynamic_switching_loss_w(50.0e-12, 150.0, 2.0e6, 1.0, 3, 0.0);
        let eta3 = nlevel_efficiency(0.05, p3, 3, 0.0);
        let eta5 = nlevel_efficiency(0.05, p3, 5, 0.85);
        assert!((eta3 - 0.05 / (0.05 + p3)).abs() < 1e-12);
        assert!((eta5 - 0.05 / (0.05 + 0.575 * p3)).abs() < 1e-12);
        assert!(eta5 > 1.6 * eta3, "3={eta3:.4}, 5={eta5:.4}");
    }

    #[test]
    fn comparison_reports_correct_rail_count() {
        assert_eq!(nlevel_rails(3), 1);
        assert_eq!(nlevel_rails(5), 2);
    }

    #[test]
    fn compare_topologies_ranks_five_level_highest() {
        let comp = compare_drive_topologies(50.0e-12, 150.0, 2.0e6, 1.0, 0.05);
        assert_eq!(comp.len(), 3);
        // 5-level with 85% CR should have highest efficiency.
        assert!(
            comp[1].efficiency > comp[0].efficiency,
            "5-level with CR must beat 3-level"
        );
        // #1909: the efficiencies are the catalog's, one source.
        assert_eq!(comp[1].cr_efficiency, typical_cr_efficiency("STHVUP32"));
        assert_eq!(comp[2].cr_efficiency, typical_cr_efficiency("MD1715"));
        // #1915: the schemes are the catalog's own five-level drives, not rebuilt tuples, and
        // each loss is that scheme's `dynamic_loss_w`.
        let five = |pn: &str| {
            crate::find_pulser(pn)
                .and_then(|ic| ic.scheme(crate::LevelChoice::Levels(5)))
                .expect("catalogued five-level part")
        };
        assert_eq!(comp[0].scheme, crate::SwitchingScheme::ReturnToZero);
        assert_eq!(comp[1].scheme, five("STHVUP32"));
        assert_eq!(comp[2].scheme, five("MD1715"));
        for c in &comp {
            let expected = c.scheme.dynamic_loss_w(50.0e-12, 150.0, 2.0e6, 1.0);
            assert!((c.dynamic_loss_w - expected).abs() <= 1e-15 * expected);
        }
    }

    #[test]
    fn nlevel_energy_per_cycle_is_consistent() {
        let e3 = nlevel_energy_per_cycle_j(50.0e-12, 150.0, 3, 0.0);
        let e5 = nlevel_energy_per_cycle_j(50.0e-12, 150.0, 5, 1.0);
        assert!((e3 - 0.5 * 50.0e-12 * 150.0 * 150.0).abs() < 1e-18);
        assert!((e5 - e3 / 2.0).abs() < 1e-18);
    }
}
