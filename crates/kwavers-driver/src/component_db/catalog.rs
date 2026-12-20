//! The static pulser-IC datasheet catalog. The table is a compile-time `static` slice — every
//! `PulserIc` field is const-constructible — so [`available_pulsers`] hands back `&'static [PulserIc]`
//! with **no per-call heap allocation** (was a `vec![…]` rebuilt on every call).

use aequitas::systems::si::quantities::ElectricPotential;

use super::pulser_ic::CurrentRating::{GuaranteedMinimum, Limit, Typical};
use super::pulser_ic::{CurrentRating, DriveMode, PulserIc, StockStatus};
use crate::driver::SwitchingScheme::{ReturnToZero, TwoLevel};
use crate::driver::{const_rating, OutputPath, OutputStage, SwitchingScheme, VoltageRange};

/// Available HV ultrasound pulser ICs with DigiKey-verified parametric data.
///
/// Returns a borrow of the compile-time catalog; callers iterate (`.iter()` / `for p in …`) or
/// index it without allocating.
#[must_use]
pub fn available_pulsers() -> &'static [PulserIc] {
    PULSERS
}

/// The catalogued IC with this part number, if any.
#[must_use]
pub fn find_pulser(part_number: &str) -> Option<&'static PulserIc> {
    PULSERS.iter().find(|p| p.part_number == part_number)
}

/// Whether a footprint name carries the part number of a catalogued IC whose multi-level drive
/// recycles charge between levels — the parts whose CR pin needs a charge-recycling bus.
#[must_use]
pub(crate) fn names_charge_recycling_ic(footprint_name: &str) -> bool {
    let up = footprint_name.to_ascii_uppercase();
    PULSERS
        .iter()
        .any(|p| p.charge_recycling() && up.contains(p.part_number))
}

/// Charge-recycling efficiency of the five-level drives of STHVUP32 / MAX14815 (dedicated
/// recycling between level drivers) and MD1715 (external FETs). Model estimates carried over from
/// `typical_cr_efficiency`, not datasheet figures; neither vendor publishes one. The one source
/// for every use in the crate: `compare_drive_topologies` reads the schemes built from them
/// (#1909, #1915).
const CR_INTEGRATED: f64 = 0.85;
const CR_EXTERNAL_FET: f64 = 0.70;

/// The checked five-level scheme with efficiency `cr`, evaluated at compile time: an efficiency
/// outside `[0, 1]` fails the build instead of reaching the catalog.
const fn five_level(cr: f64) -> SwitchingScheme {
    match SwitchingScheme::five_level(cr) {
        Some(scheme) => scheme,
        None => panic!("catalog charge-recycling efficiency outside [0, 1]"),
    }
}

pub(crate) const FIVE_LEVEL_INTEGRATED: SwitchingScheme = five_level(CR_INTEGRATED);
pub(crate) const FIVE_LEVEL_EXTERNAL_FET: SwitchingScheme = five_level(CR_EXTERNAL_FET);
const FIVE_LEVEL_NO_RECYCLING: SwitchingScheme = five_level(0.0);

const fn volts(v: f64) -> ElectricPotential {
    ElectricPotential::from_base(v)
}

/// An output stage from its `(R_on Ω, peak current A)` source and sink paths.
const fn stage(source: (f64, f64), sink: (f64, f64)) -> OutputStage {
    OutputStage {
        source: OutputPath::new(source.0, source.1),
        sink: OutputPath::new(sink.0, sink.1),
    }
}

const fn mode(
    scheme: SwitchingScheme,
    output: OutputStage,
    current_rating: CurrentRating,
) -> DriveMode {
    DriveMode {
        scheme,
        output,
        current_rating,
    }
}

/// HV7355 `MC = 1` (pulse mode): P-channel 8.0 Ω and ≥ 1.4 A, N-channel 3.0 Ω and ≥ 1.5 A.
const HV7355_PULSE: OutputStage = stage((8.0, 1.4), (3.0, 1.5));
/// HV7355 `MC = 0` (CW mode): P-channel 18 Ω and N-channel 22 Ω, ≥ 0.5 A each.
const HV7355_CW: OutputStage = stage((18.0, 0.5), (22.0, 0.5));
/// STHVUP32 3-level stage: four half-bridges in parallel, 800 mA.
const STHVUP32_PARALLEL: OutputStage = stage((5.0, 0.8), (4.0, 0.8));
/// STHVUP32 5-level stage at its 400 mA setting: two of the four half-bridges per level, so
/// half the parallel stage's current and twice its on-resistance.
const STHVUP32_FIVE_LEVEL: OutputStage = stage((10.0, 0.4), (8.0, 0.4));
const MAX14815_STAGE: OutputStage = stage((4.5, 2.0), (3.5, 2.0));
const STHV748S_STAGE: OutputStage = stage((3.5, 2.0), (2.5, 2.0));
const MD1715_STAGE: OutputStage = stage((0.5, 3.5), (0.5, 3.5));
const HV7360_STAGE: OutputStage = stage((7.0, 2.5), (6.0, 2.5));

/// The DigiKey-verified pulser-IC catalog, fixed at compile time.
///
/// Each entry is re-entered from its manufacturer's data (#1909); `output_range` follows the
/// datasheet's own wording, so a unipolar `0 to +V` part and a bipolar `0 to ±V` part are no
/// longer one unlabelled number. Fields the sources below do not give are model estimates kept
/// from the earlier catalog: `q_g_nc`, `cost_per_ch_usd`, `i_supply_per_ch_ma` for every part,
/// and as marked per entry.
///
/// * HV7355 — Microchip HV7355 data sheet (Doc. DSFP-HV7355): "0 to +150V output voltage",
///   "±1.5A source and sink current (min.)", "Up to 18MHz operating frequency", "56-Lead QFN
///   (8x8)" 0.50 mm pitch, θJA 21 °C/W, VDD 5 V,
///   VLL 3.3 V, gate-driver floating voltage 5.0 V; "eight-channel, unipolar" (product page,
///   microchip.com/en-us/product/HV7355): two levels only. Two output modes (#1920), set by the
///   MC pin ("When MC = 0, all the output stages drop the peak current to ±500mA for
///   low-voltage CW mode operation to save power"). Electrical characteristics, "Output
///   saturation current" and "Channel resistance": `MC = 1` P-channel 1.4 A min. (1.6 typ.) at
///   8.0 Ω, N-channel 1.5 A min. (1.7 typ.) at 3.0 Ω; `MC = 0` 0.5 A in the Min. column (no
///   typ. given) on both, P-channel 18 Ω, N-channel 22 Ω typ. (the Drive Mode Control table
///   gives `ISC` 0.50 A and 13 Ω; the characterised 22 Ω is taken, the larger device share).
///   The same data sheet's Features list says "±300mA current in CW mode", which no table
///   backs; the catalog takes the table's guaranteed 0.5 A minimum. Read from the Supertex
///   issue DSFP-HV7355 (rev. D011314); Microchip's reissue DS20005896A could not be opened
///   (ww1.microchip.com refuses automated reads), so its CW figure is not confirmed.
/// * STHVUP32 — ST product page (st.com/en/switches-and-multiplexers/sthvup32.html) and flyer
///   FL2210: "3- or 5-level ±100 V output waveform", "0V～±100V", "200Vpp", 32 integrated T/R
///   switches (23 Ω, 36 pF), "FCBGA168 11.5X10.5X1.35 0.8P", supplies
///   VDDP3V3 / VDDM3V3 (±2.7–3.5 V) and DVDD 1.71–1.89 V. Not verified: `f_max_mhz`, the 3-level
///   stage's on-resistance (5.0 / 4.0 Ω, a model estimate),
///   `beamforming_mem` (the page gives 32 waveform states, not a word count), θJA. Peak current
///   per scheme (#1915): "Programmable ±200 mA or ±400 mA or ±600 mA or ±800 mA source and sink
///   current in 3-level configuration (±400 mA or ±200 mA in 5-level configuration)"; "In 3-level
///   mode, the four half-bridges are driven in parallel to provide a default peak current of
///   800 mA", while in 5-level mode "each half-bridge has a current capability of 200 mA"
///   (st.com product page, read 2026-12-19); "it is possible to use only one, two or three
///   half-bridges [and] the peak current can be reduced to 200, 400 or 600 mA respectively". The
///   catalog takes each mode's maximum, a programmed limit ([`CurrentRating::Limit`]). The
///   current is set by how many 200 mA half-bridges are paralleled, so the on-resistance scales
///   inversely with it (#1920): the 5-level 400 mA setting parallels two half-bridges per level
///   where the 3-level stage parallels four, twice the on-resistance (four times at 200 mA).
/// * MAX14815 — "Octal 5-Level Pulser with T/R Switch and Embedded Beamforming", "68-Pin, 10mm x
///   10mm TQFN" (analog.com/en/products/max14815.html); MAX14815 EV kit user guide: HV rails
///   "+5V to +100V" and "-5V to -100V", "up to 2A driving current" (a maximum,
///   [`CurrentRating::Limit`]), VCC +5 V, VEE −5 V, VIO 3.3 V.
///   The data sheet is under NDA. Not verified: `f_max_mhz`, on-resistance, pitch, θJA,
///   `beamforming_mem`.
/// * STHV748S — ST product page (st.com): "0 to ±90 V output voltage", "The output stage of
///   each channel is able to provide ±2 A peak output current" (unqualified,
///   [`CurrentRating::Typical`]), "Up to 20 MHz operating frequency", "3/5-level output waveform", integrated T/R
///   switch (13.5 Ω), "VFQFPN 64 9x9x1.0 mm", 1.8–3.6 V logic. Not verified: pitch, on-resistance,
///   θJA. No recycling between its levels in this model. Its CW mode ("the peak current is
///   limited to 0.6 A") is not catalogued: no source gives its on-resistance.
/// * MD1715 — Microchip MD1715 data sheet (Doc. DSFP-MD1715): "2-channel five-level" controller
///   with the TC8020 output stage ("typical peak currents of ±3.5 amps at 200V",
///   [`CurrentRating::Typical`]), "40-Lead QFN"
///   6.00 × 6.00 mm, 0.50 mm pitch, ±4.75–12.9 V gate drive, VLL 3.3 V; MD1715DB2 demo board
///   (microchip.com): "HIGH SPEED ±100V 3.2A PULSER". Not verified: `f_max_mhz`, on-resistance
///   (TC8020), θJA.
/// * HV7360 — Microchip HV7360 data sheet (DS20005570B): "0V to ±100V Output Voltage", "±2.5A
///   Source and Sink Minimum Pulse Current" ([`CurrentRating::GuaranteedMinimum`]), "Up to 35 MHz Operating Frequency", RDS(ON) ≤ 7 Ω
///   (P) / ≤ 6 Ω (N), "22-lead CABGA" 5 × 7 mm, 0.50 mm pitch, θJA 106 °C/W, VDD 4.75–11.5 V,
///   VLL 2.25–3.63 V; "Two-or-Three-Level Ultrasound Pulser".
///
/// A bipolar part with a `+V, 0, −V` output stage can also switch `+V ↔ −V` directly, so every
/// bipolar entry lists [`SwitchingScheme::TwoLevel`] too, and every five-level part lists its
/// return-to-zero subset; those two are inferred from the level set, not quoted, and take the
/// output stage of the datasheet mode whose stage they use (the 3-level stage for STHVUP32; a
/// part quoting one current gives it for every mode). Where no source gives on-resistance
/// (marked above), the source/sink figures are model estimates carried over from the earlier
/// catalog's charge/discharge `r_on_ohm` / `r_on_disch_ohm`.
///
/// `output_pin_capacitance_pf` and `decoupling_per_ch_uf` are model estimates carried over from
/// the part-number tables they replace (#1915); no source above gives them.
static PULSERS: &[PulserIc] = &[
    PulserIc {
        part_number: "HV7355K6-G",
        vendor: "Microchip",
        channels: 8,
        output_range: const_rating(VoltageRange::unipolar(volts(150.0))),
        drive_modes: &[
            mode(TwoLevel, HV7355_PULSE, GuaranteedMinimum),
            mode(TwoLevel, HV7355_CW, GuaranteedMinimum),
        ],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 18.0,
        q_g_nc: 20.0,
        v_gate_v: 5.0,
        package: "QFN-56",
        package_size_mm: (8.0, 8.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 21.0,
        cost_per_ch_usd: 4.50,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[5.0, 3.3],
        i_supply_per_ch_ma: 2.5,
        pattern_memory: false,
        output_pin_capacitance_pf: 15.0,
        decoupling_per_ch_uf: 1.0,
    },
    PulserIc {
        part_number: "STHVUP32",
        vendor: "STMicroelectronics",
        channels: 32,
        output_range: const_rating(VoltageRange::bipolar(volts(100.0))),
        drive_modes: &[
            mode(TwoLevel, STHVUP32_PARALLEL, Limit),
            mode(ReturnToZero, STHVUP32_PARALLEL, Limit),
            mode(FIVE_LEVEL_INTEGRATED, STHVUP32_FIVE_LEVEL, Limit),
        ],
        tr_switch: true,
        beamforming_mem: Some(32 * 1024),
        f_max_mhz: 15.0,
        q_g_nc: 35.0,
        v_gate_v: 3.3,
        package: "FCBGA-168",
        package_size_mm: (11.5, 10.5),
        pitch_mm: 0.8,
        r_th_ja_k_per_w: 18.0,
        cost_per_ch_usd: 3.20,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[3.3, -3.3, 1.8],
        i_supply_per_ch_ma: 3.0,
        pattern_memory: true,
        output_pin_capacitance_pf: 8.0,
        decoupling_per_ch_uf: 0.47,
    },
    PulserIc {
        part_number: "MAX14815",
        vendor: "Analog Devices",
        channels: 8,
        output_range: const_rating(VoltageRange::bipolar(volts(100.0))),
        drive_modes: &[
            mode(TwoLevel, MAX14815_STAGE, Limit),
            mode(ReturnToZero, MAX14815_STAGE, Limit),
            mode(FIVE_LEVEL_INTEGRATED, MAX14815_STAGE, Limit),
        ],
        tr_switch: true,
        beamforming_mem: Some(8 * 4096),
        f_max_mhz: 20.0,
        q_g_nc: 25.0,
        v_gate_v: 3.3,
        package: "TQFN-68",
        package_size_mm: (10.0, 10.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 22.0,
        cost_per_ch_usd: 5.80,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[5.0, -5.0, 3.3],
        i_supply_per_ch_ma: 4.0,
        pattern_memory: true,
        output_pin_capacitance_pf: 6.0,
        decoupling_per_ch_uf: 0.33,
    },
    PulserIc {
        part_number: "STHV748S",
        vendor: "STMicroelectronics",
        channels: 4,
        output_range: const_rating(VoltageRange::bipolar(volts(90.0))),
        drive_modes: &[
            mode(TwoLevel, STHV748S_STAGE, Typical),
            mode(ReturnToZero, STHV748S_STAGE, Typical),
            mode(FIVE_LEVEL_NO_RECYCLING, STHV748S_STAGE, Typical),
        ],
        tr_switch: true,
        beamforming_mem: None,
        f_max_mhz: 20.0,
        q_g_nc: 30.0,
        v_gate_v: 3.3,
        package: "VFQFPN-64",
        package_size_mm: (9.0, 9.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 24.0,
        cost_per_ch_usd: 2.80,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[3.3],
        i_supply_per_ch_ma: 3.0,
        pattern_memory: false,
        output_pin_capacitance_pf: 10.0,
        decoupling_per_ch_uf: 0.47,
    },
    PulserIc {
        part_number: "MD1715",
        vendor: "Microchip",
        channels: 2,
        output_range: const_rating(VoltageRange::bipolar(volts(100.0))),
        drive_modes: &[
            mode(TwoLevel, MD1715_STAGE, Typical),
            mode(ReturnToZero, MD1715_STAGE, Typical),
            mode(FIVE_LEVEL_EXTERNAL_FET, MD1715_STAGE, Typical),
        ],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 7.0,
        q_g_nc: 50.0,
        v_gate_v: 12.0,
        package: "QFN-40",
        package_size_mm: (6.0, 6.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 30.0,
        cost_per_ch_usd: 2.50,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[12.0, -12.0, 3.3],
        i_supply_per_ch_ma: 8.0,
        pattern_memory: false,
        output_pin_capacitance_pf: 20.0,
        decoupling_per_ch_uf: 2.2,
    },
    PulserIc {
        part_number: "HV7360",
        vendor: "Microchip",
        channels: 1,
        output_range: const_rating(VoltageRange::bipolar(volts(100.0))),
        drive_modes: &[
            mode(TwoLevel, HV7360_STAGE, GuaranteedMinimum),
            mode(ReturnToZero, HV7360_STAGE, GuaranteedMinimum),
        ],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 35.0,
        q_g_nc: 15.0,
        v_gate_v: 5.0,
        package: "CABGA-22",
        package_size_mm: (5.0, 7.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 106.0,
        cost_per_ch_usd: 4.00,
        stock_status: StockStatus::Active,
        low_voltage_supplies: &[5.0, 3.3],
        i_supply_per_ch_ma: 2.0,
        pattern_memory: false,
        output_pin_capacitance_pf: 5.0,
        decoupling_per_ch_uf: 0.22,
    },
];
