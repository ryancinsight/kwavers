//! The [`PulserIc`] datasheet record, the [`StockStatus`] availability enum, and the per-IC derived
//! property accessors (pin capacitance, supply/signal pin counts, decoupling, package and board
//! area). All fields are `&'static str` / scalar / `&'static [_]`, so `PulserIc` is fully
//! const-constructible — the catalog table is a compile-time `static`.

use aequitas::systems::si::quantities::ElectricPotential;

use crate::driver::{select_scheme, LevelChoice, SwitchingScheme, VoltageDerating, VoltageRange};

/// Ultrasound pulser IC parametric model.
#[derive(Debug, Clone)]
pub struct PulserIc {
    /// Manufacturer part number.
    pub part_number: &'static str,
    /// Manufacturer name.
    pub vendor: &'static str,
    /// Number of independent output channels.
    pub channels: usize,
    /// Output-voltage rating referred to ground, as the datasheet quotes it (`0 to +150 V` is
    /// [`VoltageRange::unipolar`], `0 to ±100 V` [`VoltageRange::bipolar`]); a drive's `V_pp` is
    /// compared with it through [`PulserIc::scheme_for`] (#1909).
    pub output_range: VoltageRange,
    /// Maximum per-channel current (A).
    pub i_max_a: f64,
    /// Output on-resistance per channel, charge path (Ω).
    pub r_on_ohm: f64,
    /// Output on-resistance per channel, discharge path (Ω).
    pub r_on_disch_ohm: f64,
    /// Drive waveforms the IC supports, from its datasheet, ordered by level count; a
    /// [`SwitchingScheme::MultiLevel`] entry carries its charge-recycling efficiency (#1875).
    pub schemes: &'static [SwitchingScheme],
    /// Integrated T/R switch for receive mode.
    pub tr_switch: bool,
    /// Integrated beamforming delay memory (channels × words).
    pub beamforming_mem: Option<usize>,
    /// Maximum switching frequency (MHz).
    pub f_max_mhz: f64,
    /// Gate charge per channel (nC).
    pub q_g_nc: f64,
    /// Supply voltage for gate drive (V).
    pub v_gate_v: f64,
    /// Package name.
    pub package: &'static str,
    /// Package body size (mm × mm).
    pub package_size_mm: (f64, f64),
    /// Package pitch (mm).
    pub pitch_mm: f64,
    /// Thermal resistance junction-to-ambient (K/W) — 0 if unknown.
    pub r_th_ja_k_per_w: f64,
    /// Typical cost per channel at quantity 1k ($).
    pub cost_per_ch_usd: f64,
    /// DigiKey stock status.
    pub stock_status: StockStatus,
    /// Low-voltage (logic, gate-drive, bias) supplies (V). The high-voltage rails are the
    /// [`PulserIc::output_range`] rails and are not repeated here (#1909).
    pub low_voltage_supplies: &'static [f64],
    /// Supply current per channel at max frequency (mA).
    pub i_supply_per_ch_ma: f64,
    /// Whether integrated pattern memory exists.
    pub pattern_memory: bool,
}

impl PulserIc {
    /// Largest number of output levels the IC drives (0 if it lists no scheme).
    #[must_use]
    pub fn max_levels(&self) -> usize {
        self.schemes.iter().map(|s| s.n_levels()).max().unwrap_or(0)
    }

    /// The supported scheme `choice` names, or `None` when the IC has none with that level count.
    #[must_use]
    pub fn scheme(&self, choice: LevelChoice) -> Option<SwitchingScheme> {
        select_scheme(self.schemes.iter().copied(), choice)
    }

    /// The supported scheme `choice` names among those whose `v_pp` drive fits
    /// [`PulserIc::output_range`] ([`VoltageRange::excursion`]); `None` when none fits (#1909).
    /// `LowestLoss` therefore falls back to two-level when only the full rail span reaches `v_pp`.
    #[must_use]
    pub fn scheme_for(
        &self,
        choice: LevelChoice,
        v_pp: ElectricPotential,
    ) -> Option<SwitchingScheme> {
        self.scheme_for_derated(choice, v_pp, VoltageDerating::NONE)
    }

    /// [`PulserIc::scheme_for`] against the output range derated by `derating`
    /// ([`VoltageRange::derated`]): a design keeping a voltage margin below the rails (#1915).
    #[must_use]
    pub fn scheme_for_derated(
        &self,
        choice: LevelChoice,
        v_pp: ElectricPotential,
        derating: VoltageDerating,
    ) -> Option<SwitchingScheme> {
        let rails = self.output_range.derated(derating);
        select_scheme(
            self.schemes
                .iter()
                .copied()
                .filter(|&s| rails.excursion(s, v_pp).is_some()),
            choice,
        )
    }

    /// Number of supply rails: the one or two high-voltage output rails plus the low-voltage
    /// supplies.
    #[must_use]
    pub fn supply_rail_count(&self) -> usize {
        self.output_range.rail_count() + self.low_voltage_supplies.len()
    }

    /// The IC's default drive waveform: its lowest-loss supported scheme (fewest levels on a
    /// tie), e.g. two-level for the unipolar HV7355 and five-level with recycling for STHVUP32.
    /// `None` only for an IC that lists no scheme.
    #[must_use]
    pub fn default_scheme(&self) -> Option<SwitchingScheme> {
        self.scheme(LevelChoice::LowestLoss)
    }

    /// Whether any supported scheme recycles charge between levels (`cr_efficiency > 0`).
    #[must_use]
    pub fn charge_recycling(&self) -> bool {
        self.schemes.iter().any(|s| s.cr_efficiency() > 0.0)
    }
}

/// DigiKey stock availability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StockStatus {
    /// In stock, active part.
    Active,
    /// Evaluation sample or last-time buy.
    Limited,
    /// Not recommended for new designs.
    Nrfnd,
}

/// Per-channel output pin capacitance including ESD and PCB parasitics (pF).
/// Used for load-aware routing and loss computation.
#[must_use]
pub fn output_pin_capacitance_pf(part: &PulserIc) -> f64 {
    match part.part_number {
        "HV7355K6-G" => 15.0,
        "STHVUP32" => 8.0,
        "MAX14815" => 6.0,
        "STHV748S" => 10.0,
        "MD1715" => 20.0,
        "HV7360" => 5.0,
        _ => 12.0,
    }
}

/// Number of supply pins per channel — drives PDN complexity.
#[must_use]
pub fn supply_pins_per_ch(part: &PulserIc) -> usize {
    part.supply_rail_count() * 2
}

/// Recommended decoupling capacitance per channel (µF).
#[must_use]
pub fn decoupling_per_ch_uf(part: &PulserIc) -> f64 {
    match part.part_number {
        "HV7355K6-G" => 1.0,
        "STHVUP32" => 0.47,
        "MAX14815" => 0.33,
        "STHV748S" => 0.47,
        "MD1715" => 2.2,
        "HV7360" => 0.22,
        _ => 1.0,
    }
}

/// Per-channel pin count for high-level topology / fanout estimation.
#[must_use]
pub fn signal_pins_per_ch(part: &PulserIc) -> usize {
    let base = if part.beamforming_mem.is_some() { 4 } else { 3 };
    base + usize::from(part.tr_switch) + part.supply_rail_count()
}

/// Area (mm²) of one instance in the given package.
#[must_use]
pub fn pkg_area_mm2(part: &PulserIc) -> f64 {
    part.package_size_mm.0 * part.package_size_mm.1
}

/// Estimate board area (mm²) needed for `n` channels of the given pulser IC,
/// including decoupling capacitors, bypass caps, and routing fanout.
///
/// Conservative multipliers by channel density:
/// - ≥32 channels: 1.5× — BGA integrates decoupling internally; per-channel routing overhead
///   is low because many signal balls share the same power domain.
/// - ≥8 channels: 3× — QFN/MLF parts need external decoupling per supply.
/// - ≥4 channels: 5× — fewer channels per IC means more support components proportionally.
/// - 1–3 channels: 8× — single/dual-channel parts have many external components per channel.
#[must_use]
pub fn board_area_per_n_channels_mm2(part: &PulserIc, n: usize) -> f64 {
    let multiplier = if part.channels >= 32 {
        1.5
    } else if part.channels >= 8 {
        3.0
    } else if part.channels >= 4 {
        5.0
    } else {
        8.0
    };
    let ics = n.div_ceil(part.channels);
    pkg_area_mm2(part) * multiplier * ics as f64
}
