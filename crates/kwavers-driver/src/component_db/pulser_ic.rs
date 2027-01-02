//! The [`PulserIc`] datasheet record, its per-scheme [`DriveMode`] rows (output stage and
//! [`CurrentRating`]), the [`StockStatus`]
//! availability enum, and the per-IC derived property accessors (pin capacitance, supply/signal pin counts, decoupling, package and board
//! area). All fields are `&'static str` / scalar / `&'static [_]`, so `PulserIc` is fully
//! const-constructible — the catalog table is a compile-time `static`.

use aequitas_014::systems::si::quantities::ElectricPotential;

use crate::driver::{
    select_scheme, LevelChoice, OutputStage, PulserOp, SwitchingScheme, VoltageDerating,
    VoltageRange,
};

/// Clamp/body-diode reverse-recovery charge (C) the loss model assumes for every catalogued part;
/// no source in the catalog gives a per-part figure, so the comparison and the energy budget share
/// this one model estimate through [`PulserIc::operating_point`].
const Q_RR_MODEL_C: f64 = 5.0e-9;

/// What a datasheet's peak output-current figure guarantees (#1920).
///
/// None of the catalogued figures is an absolute-maximum (damage) rating: each says how much
/// current the output stage delivers before it saturates, so a load asking for more is
/// current-limited, not destroyed. The kind says how certain that is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurrentRating {
    /// A tested minimum ("min." column): every part delivers at least this much, so a load that
    /// asks for no more is never current-limited, and one that asks for more may be. The
    /// saturation-aware loss split at this figure bounds the device's share from above.
    GuaranteedMinimum,
    /// A typical or unqualified headline figure: a typical part saturates at about this current,
    /// but individual parts may deliver less.
    Typical,
    /// A designed or programmed limit the output does not exceed (e.g. STHVUP32's per
    /// half-bridge 200 mA): a load asking for more is current-limited at exactly this figure.
    Limit,
}

/// One drive waveform an IC supports, with the output stage that drives it: each path's
/// on-resistance and the peak current the datasheet gives for it (#1915, #1920).
///
/// Current and on-resistance are per mode because a part's output stage is configured
/// differently per waveform or mode pin: STHVUP32 parallels its four half-bridges for 3-level
/// drive (±800 mA) but uses at most two per level in 5-level drive (±400 mA, about twice the
/// on-resistance), and HV7355's `MC = 0` continuous-wave mode drops to ±0.5 A at 18 Ω.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriveMode {
    /// The waveform; a [`SwitchingScheme::MultiLevel`] entry carries its charge-recycling
    /// efficiency (#1875).
    pub scheme: SwitchingScheme,
    /// Charge (source) and discharge (sink) paths: on-resistance and peak current per channel.
    pub output: OutputStage,
    /// Rating of the rail paths. A separate ground clamp has its own peak.
    pub current_rating: CurrentRating,
}

impl DriveMode {
    /// The smaller of the source and sink peak currents (A), excluding the optional ground clamp.
    #[must_use]
    pub fn peak_current_a(&self) -> f64 {
        self.output
            .source
            .peak_current_a
            .min(self.output.sink.peak_current_a)
    }
}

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
    /// Drive waveforms the IC supports, from its datasheet, ordered by level count, each with its
    /// output stage: on-resistance and peak output current of the charge and discharge paths
    /// ([`DriveMode`], #1915, #1920). Where a part has several modes for one waveform (HV7355's
    /// `MC` pin), the full-current mode is listed first and is the one the scheme selectors
    /// pick.
    pub drive_modes: &'static [DriveMode],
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
    /// Per-channel output pin capacitance including ESD and PCB parasitics (pF), for load-aware
    /// routing and loss computation.
    pub output_pin_capacitance_pf: f64,
    /// Recommended decoupling capacitance per channel (µF).
    pub decoupling_per_ch_uf: f64,
}

impl PulserIc {
    /// The supported drive waveforms, each once, in [`PulserIc::drive_modes`] order. A part with
    /// several modes for one waveform (HV7355's pulse and CW modes, both two-level) lists that
    /// waveform once; its other modes are reached through [`PulserIc::drive_modes`] (#1920).
    pub fn schemes(&self) -> impl Iterator<Item = SwitchingScheme> + '_ {
        self.drive_modes
            .iter()
            .enumerate()
            .filter(|&(i, m)| !self.drive_modes[..i].iter().any(|e| e.scheme == m.scheme))
            .map(|(_, m)| m.scheme)
    }

    /// The first-listed mode driving `scheme` (its full-current mode), or `None` when the IC
    /// does not support it (#1920).
    #[must_use]
    pub fn drive_mode(&self, scheme: SwitchingScheme) -> Option<&'static DriveMode> {
        self.drive_modes.iter().find(|m| m.scheme == scheme)
    }

    /// Largest number of output levels the IC drives (0 if it lists no scheme).
    #[must_use]
    pub fn max_levels(&self) -> usize {
        self.schemes().map(|s| s.n_levels()).max().unwrap_or(0)
    }

    /// The supported scheme `choice` names, or `None` when the IC has none with that level count.
    #[must_use]
    pub fn scheme(&self, choice: LevelChoice) -> Option<SwitchingScheme> {
        select_scheme(self.schemes(), choice)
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
            self.schemes()
                .filter(|&s| rails.excursion(s, v_pp).is_some()),
            choice,
        )
    }

    /// The [`DriveMode`] of [`PulserIc::scheme_for_derated`]'s scheme
    /// ([`PulserIc::drive_mode`]), carrying the output stage the loss model and the current
    /// check use (#1920).
    #[must_use]
    pub fn mode_for_derated(
        &self,
        choice: LevelChoice,
        v_pp: ElectricPotential,
        derating: VoltageDerating,
    ) -> Option<&'static DriveMode> {
        self.scheme_for_derated(choice, v_pp, derating)
            .and_then(|s| self.drive_mode(s))
    }

    /// The loss-model operating point of one channel of this IC driving `c_load_f` through `v_pp`
    /// in `mode` behind an `r_series_ohm` damping resistor. The output stage (on-resistance and
    /// saturation current of both paths) comes from `mode`, gate charge and gate-drive voltage
    /// from the catalog, so every caller evaluates a part the same way (#1915, #1920). `mode` is
    /// taken as given; pick it with [`PulserIc::mode_for_derated`] or from
    /// [`PulserIc::drive_modes`].
    #[must_use]
    pub fn operating_point(
        &self,
        mode: &DriveMode,
        drive_hz: f64,
        duty: f64,
        c_load_f: f64,
        v_pp: f64,
        r_series_ohm: f64,
    ) -> PulserOp {
        PulserOp {
            drive_hz,
            duty,
            c_load_f,
            v_pp,
            scheme: mode.scheme,
            dwell: crate::DwellPattern::default(),
            output: mode.output,
            r_series_ohm,
            q_g_c: self.q_g_nc * 1.0e-9,
            v_gate: self.v_gate_v,
            q_rr_c: Q_RR_MODEL_C,
        }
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
        self.schemes().any(|s| s.cr_efficiency() > 0.0)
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

/// Per-channel output pin capacitance including ESD and PCB parasitics (pF): the catalog's
/// [`PulserIc::output_pin_capacitance_pf`]. Used for load-aware routing and loss computation.
#[must_use]
pub fn output_pin_capacitance_pf(part: &PulserIc) -> f64 {
    part.output_pin_capacitance_pf
}

/// Number of supply pins per channel — drives PDN complexity.
#[must_use]
pub fn supply_pins_per_ch(part: &PulserIc) -> usize {
    part.supply_rail_count() * 2
}

/// Recommended decoupling capacitance per channel (µF): the catalog's
/// [`PulserIc::decoupling_per_ch_uf`].
#[must_use]
pub fn decoupling_per_ch_uf(part: &PulserIc) -> f64 {
    part.decoupling_per_ch_uf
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
