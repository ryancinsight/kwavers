//! Candidate-IC comparison and the 96-channel recommendation: filter the catalog to viable parts,
//! run each through the pulser loss model, and rank by a composite cost/power/area/routing score.

use aequitas_014::systems::si::quantities::ElectricPotential;

use crate::driver::{pulser_dissipation, LevelChoice, SwitchingScheme, VoltageDerating};

use super::catalog::available_pulsers;
use super::pulser_ic::{board_area_per_n_channels_mm2, CurrentRating, StockStatus};

/// Comparison result between two pulser ICs for a given operating point.
#[derive(Debug, Clone)]
pub struct PulserComparison {
    /// Manufacturer part number of the evaluated IC.
    pub part_number: &'static str,
    /// Total output channels covered by the selected IC count.
    pub total_channels: usize,
    /// Number of IC packages required to cover all channels.
    pub ics_required: usize,
    /// Aggregate component cost at quantity 1k (USD).
    pub total_cost_usd: f64,
    /// Combined package footprint area for all ICs (mm²).
    pub total_pkg_area_mm2: f64,
    /// Drive waveform the IC was evaluated with (#1875).
    pub scheme: SwitchingScheme,
    /// Total power dissipated across all ICs at the operating point (W), with the dynamic loss
    /// split by the saturation-aware model when the output is current-limited (#1920).
    pub total_dissipation_w: f64,
    /// Largest current one channel's edge asks of the output, `ΔV/(R_on + 56 Ω)`, as if it did
    /// not saturate (A) (#1920).
    pub peak_edge_current_a: f64,
    /// Whether that current exceeds the mode's peak-current figure on the charge or the discharge
    /// path, so the output is current-limited at this operating point (#1920).
    pub current_limited: bool,
    /// What the part's peak-current figure guarantees: with
    /// [`CurrentRating::GuaranteedMinimum`] `current_limited` means "may saturate", with
    /// [`CurrentRating::Limit`] it means "does" (#1920).
    pub current_rating: CurrentRating,
    /// True if the IC includes an integrated beamforming delay block.
    pub beamformer_integrated: bool,
    /// True if the IC includes an integrated T/R switch.
    pub tr_switch_integrated: bool,
    /// True if charge recycling between output levels is supported.
    pub charge_recycling_enabled: bool,
    /// Estimated PCB layer count driven by routing complexity.
    pub pcb_layers_estimate: usize,
    /// Estimated routed via count for the assembled design.
    pub routed_vias_estimate: usize,
    /// Composite optimisation score (lower is better).
    pub score: f64,
}

/// Compare pulser IC candidates for a given channel count and operating point, each driven with
/// its lowest-loss waveform among those whose `v_pp` swing fits its output rails
/// ([`super::PulserIc::scheme_for`]). `v_pp` is the drive's peak-to-peak swing, the quantity the
/// loss model uses, so a ±100 V part qualifies up to 200 Vpp and a `0 to +150 V` part up to
/// 150 Vpp (#1909). Each part's load current is checked against its drive mode's peak-current
/// figure and reported in [`PulserComparison::current_limited`]; a current-limited part stays a
/// candidate, since saturating is not a damage rating, and its device loss is the
/// saturation-aware split (#1920).
/// Returns a list of viable candidates ranked by composite score (lower is better).
#[must_use]
pub fn compare_pulsers(
    n_channels: usize,
    v_pp: ElectricPotential,
    f_drive_mhz: f64,
    duty: f64,
    c_load_pf: f64,
) -> Vec<PulserComparison> {
    compare_pulsers_at_levels(
        n_channels,
        v_pp,
        f_drive_mhz,
        duty,
        c_load_pf,
        LevelChoice::LowestLoss,
    )
}

/// [`compare_pulsers`] with the drive waveform `levels` picks from each IC's supported schemes
/// (`LevelChoice::Levels(3)` compares every return-to-zero-capable part as return-to-zero); ICs
/// that cannot drive it at `v_pp` within their output rails are left out (#1875, #1909).
#[must_use]
pub fn compare_pulsers_at_levels(
    n_channels: usize,
    v_pp: ElectricPotential,
    f_drive_mhz: f64,
    duty: f64,
    c_load_pf: f64,
    levels: LevelChoice,
) -> Vec<PulserComparison> {
    compare_pulsers_with_dwell(
        n_channels,
        v_pp,
        f_drive_mhz,
        duty,
        c_load_pf,
        levels,
        crate::DwellPattern::default(),
    )
}

/// Rank only parts whose selected waveform settles at the specified dwell.
/// The series resistor is 56 Ω per channel. No alternative scheme is substituted.
#[must_use]
pub fn compare_pulsers_with_dwell(
    n_channels: usize,
    v_pp: ElectricPotential,
    f_drive_mhz: f64,
    duty: f64,
    c_load_pf: f64,
    levels: LevelChoice,
    dwell: crate::DwellPattern,
) -> Vec<PulserComparison> {
    if !f_drive_mhz.is_finite()
        || f_drive_mhz <= 0.0
        || !c_load_pf.is_finite()
        || c_load_pf <= 0.0
        || !(0.0..=1.0).contains(&duty)
    {
        return Vec::new();
    }
    let mut results: Vec<PulserComparison> = available_pulsers()
        .iter()
        .filter(|ic| ic.stock_status == StockStatus::Active)
        .filter(|ic| ic.f_max_mhz >= f_drive_mhz)
        .filter_map(|ic| {
            ic.mode_for_derated(levels, v_pp, VoltageDerating::NONE)
                .map(|mode| (ic, mode))
        })
        .filter_map(|(ic, mode)| {
            let ics_required = n_channels.div_ceil(ic.channels);
            let scheme = mode.scheme;
            let op = ic.operating_point(
                mode,
                f_drive_mhz * 1.0e6,
                duty,
                c_load_pf * 1.0e-12,
                v_pp.into_base(),
                56.0,
            );
            let diss = pulser_dissipation(&op.with_dwell(dwell));
            if !diss.edges_settle() || !diss.device_total.is_finite() {
                return None;
            }

            let total_dissipation_w = diss.device_total * ics_required as f64 * ic.channels as f64;
            let total_cost_usd = ic.cost_per_ch_usd * n_channels as f64;
            let total_pkg_area_mm2 =
                ic.package_size_mm.0 * ic.package_size_mm.1 * ics_required as f64;

            let beamformer_integrated = ic.beamforming_mem.is_some();
            let tr_switch_integrated = ic.tr_switch;

            let pcb_layers_estimate = if ic.package.contains("BGA") || ic.channels >= 32 {
                6
            } else if ic.channels >= 8 {
                4
            } else {
                2
            };

            let routed_vias_estimate = n_channels
                * match ic.channels {
                    32 => 4,
                    8 => 8,
                    4 => 6,
                    _ => 10,
                };

            // Board area for scoring uses the per-channel area estimate (which accounts
            // for decoupling, routing keepouts, and channel-density amortisation) rather
            // than raw package area × IC count, which incorrectly rewards many small chips.
            let score_area_mm2 = board_area_per_n_channels_mm2(ic, n_channels);

            let mut score = total_cost_usd
                + total_dissipation_w * 10.0
                + score_area_mm2 * 0.5
                + routed_vias_estimate as f64 * 0.1
                + ics_required as f64 * 5.0; // assembly + handling cost per IC

            if beamformer_integrated {
                score *= 0.85;
            }
            if tr_switch_integrated {
                score *= 0.90;
            }

            Some(PulserComparison {
                part_number: ic.part_number,
                total_channels: n_channels,
                ics_required,
                total_cost_usd,
                total_pkg_area_mm2,
                scheme,
                total_dissipation_w,
                peak_edge_current_a: diss.peak_edge_current_a,
                current_limited: diss.current_limited,
                current_rating: mode.current_rating,
                beamformer_integrated,
                tr_switch_integrated,
                charge_recycling_enabled: scheme.cr_efficiency() > 0.0,
                pcb_layers_estimate,
                routed_vias_estimate,
                score,
            })
        })
        .collect();

    results.sort_by(|a, b| a.score.total_cmp(&b.score));
    results
}

/// ICs of interest for the current 96-channel HoloHV design (150 Vpp, 2 MHz),
/// with a recommended decision based on the trade-off.
#[must_use]
pub fn recommend_96ch_architecture() -> &'static str {
    let results = compare_pulsers(96, ElectricPotential::from_base(150.0), 2.0, 0.5, 50.0);
    results
        .first()
        .map(|r| r.part_number)
        .unwrap_or("HV7355K6-G")
}
