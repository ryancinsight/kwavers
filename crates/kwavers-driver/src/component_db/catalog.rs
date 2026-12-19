//! The static pulser-IC datasheet catalog. The table is a compile-time `static` slice — every
//! `PulserIc` field is const-constructible — so [`available_pulsers`] hands back `&'static [PulserIc]`
//! with **no per-call heap allocation** (was a `vec![…]` rebuilt on every call).

use aequitas::systems::si::quantities::ElectricPotential;

use super::pulser_ic::{DriveMode, PulserIc, StockStatus};
use crate::driver::SwitchingScheme::{ReturnToZero, TwoLevel};
use crate::driver::{const_rating, SwitchingScheme, VoltageRange};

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

const fn mode(scheme: SwitchingScheme, peak_current_a: f64) -> DriveMode {
    DriveMode {
        scheme,
        peak_current_a,
    }
}

/// The DigiKey-verified pulser-IC catalog, fixed at compile time.
///
/// Each entry is re-entered from its manufacturer's data (#1909); `output_range` follows the
/// datasheet's own wording, so a unipolar `0 to +V` part and a bipolar `0 to ±V` part are no
/// longer one unlabelled number. Fields the sources below do not give are model estimates kept
/// from the earlier catalog: `q_g_nc`, `cost_per_ch_usd`, `i_supply_per_ch_ma` for every part,
/// and as marked per entry.
///
/// * HV7355 — Microchip HV7355 data sheet (Doc. DSFP-HV7355): "0 to +150V output voltage",
///   "±1.5A source and sink current (min.)", "Up to 18MHz operating frequency", P/N channel
///   resistance 8.0 / 3.0 Ω (MC = 1), "56-Lead QFN (8x8)" 0.50 mm pitch, θJA 21 °C/W, VDD 5 V,
///   VLL 3.3 V, gate-driver floating voltage 5.0 V; "eight-channel, unipolar" (product page,
///   microchip.com/en-us/product/HV7355): two levels only.
/// * STHVUP32 — ST product page (st.com/en/switches-and-multiplexers/sthvup32.html) and flyer
///   FL2210: "3- or 5-level ±100 V output waveform", "0V～±100V", "200Vpp", 32 integrated T/R
///   switches (23 Ω, 36 pF), "FCBGA168 11.5X10.5X1.35 0.8P", supplies
///   VDDP3V3 / VDDM3V3 (±2.7–3.5 V) and DVDD 1.71–1.89 V. Not verified: `f_max_mhz`, on-resistance,
///   `beamforming_mem` (the page gives 32 waveform states, not a word count), θJA. Peak current
///   per scheme (#1915): "Programmable ±200 mA or ±400 mA or ±600 mA or ±800 mA source and sink
///   current in 3-level configuration (±400 mA or ±200 mA in 5-level configuration)"; "In 3-level
///   mode, the four half-bridges are driven in parallel to provide a default peak current of
///   800 mA", while in 5-level mode "each half-bridge has a current capability of 200 mA"
///   (st.com product page, read 2026-12-19). The catalog takes each mode's maximum.
/// * MAX14815 — "Octal 5-Level Pulser with T/R Switch and Embedded Beamforming", "68-Pin, 10mm x
///   10mm TQFN" (analog.com/en/products/max14815.html); MAX14815 EV kit user guide: HV rails
///   "+5V to +100V" and "-5V to -100V", "up to 2A driving current", VCC +5 V, VEE −5 V, VIO 3.3 V.
///   The data sheet is under NDA. Not verified: `f_max_mhz`, on-resistance, pitch, θJA,
///   `beamforming_mem`.
/// * STHV748S — ST product page (st.com): "0 to ±90 V output voltage", "±2 A peak output
///   current", "Up to 20 MHz operating frequency", "3/5-level output waveform", integrated T/R
///   switch (13.5 Ω), "VFQFPN 64 9x9x1.0 mm", 1.8–3.6 V logic. Not verified: pitch, on-resistance,
///   θJA. No recycling between its levels in this model.
/// * MD1715 — Microchip MD1715 data sheet (Doc. DSFP-MD1715): "2-channel five-level" controller
///   with the TC8020 output stage ("typical peak currents of ±3.5 amps at 200V"), "40-Lead QFN"
///   6.00 × 6.00 mm, 0.50 mm pitch, ±4.75–12.9 V gate drive, VLL 3.3 V; MD1715DB2 demo board
///   (microchip.com): "HIGH SPEED ±100V 3.2A PULSER". Not verified: `f_max_mhz`, on-resistance
///   (TC8020), θJA.
/// * HV7360 — Microchip HV7360 data sheet (DS20005570B): "0V to ±100V Output Voltage", "±2.5A
///   Source and Sink Minimum Pulse Current", "Up to 35 MHz Operating Frequency", RDS(ON) ≤ 7 Ω
///   (P) / ≤ 6 Ω (N), "22-lead CABGA" 5 × 7 mm, 0.50 mm pitch, θJA 106 °C/W, VDD 4.75–11.5 V,
///   VLL 2.25–3.63 V; "Two-or-Three-Level Ultrasound Pulser".
///
/// A bipolar part with a `+V, 0, −V` output stage can also switch `+V ↔ −V` directly, so every
/// bipolar entry lists [`SwitchingScheme::TwoLevel`] too, and every five-level part lists its
/// return-to-zero subset; those two are inferred from the level set, not quoted, and take the
/// peak current of the datasheet mode whose output stage they use (the 3-level stage for STHVUP32;
/// a part quoting one current gives it for every mode).
///
/// `output_pin_capacitance_pf` and `decoupling_per_ch_uf` are model estimates carried over from
/// the part-number tables they replace (#1915); no source above gives them.
static PULSERS: &[PulserIc] = &[
    PulserIc {
        part_number: "HV7355K6-G",
        vendor: "Microchip",
        channels: 8,
        output_range: const_rating(VoltageRange::unipolar(volts(150.0))),
        r_on_ohm: 8.0,
        r_on_disch_ohm: 3.0,
        drive_modes: &[mode(TwoLevel, 1.5)],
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
        r_on_ohm: 5.0,
        r_on_disch_ohm: 4.0,
        drive_modes: &[
            mode(TwoLevel, 0.8),
            mode(ReturnToZero, 0.8),
            mode(FIVE_LEVEL_INTEGRATED, 0.4),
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
        r_on_ohm: 4.5,
        r_on_disch_ohm: 3.5,
        drive_modes: &[
            mode(TwoLevel, 2.0),
            mode(ReturnToZero, 2.0),
            mode(FIVE_LEVEL_INTEGRATED, 2.0),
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
        r_on_ohm: 3.5,
        r_on_disch_ohm: 2.5,
        drive_modes: &[
            mode(TwoLevel, 2.0),
            mode(ReturnToZero, 2.0),
            mode(FIVE_LEVEL_NO_RECYCLING, 2.0),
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
        r_on_ohm: 0.5,
        r_on_disch_ohm: 0.5,
        drive_modes: &[
            mode(TwoLevel, 3.5),
            mode(ReturnToZero, 3.5),
            mode(FIVE_LEVEL_EXTERNAL_FET, 3.5),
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
        r_on_ohm: 7.0,
        r_on_disch_ohm: 6.0,
        drive_modes: &[mode(TwoLevel, 2.5), mode(ReturnToZero, 2.5)],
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
