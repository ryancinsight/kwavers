//! The static pulser-IC datasheet catalog. The table is a compile-time `static` slice — every
//! `PulserIc` field is const-constructible — so [`available_pulsers`] hands back `&'static [PulserIc]`
//! with **no per-call heap allocation** (was a `vec![…]` rebuilt on every call).

use super::pulser_ic::{PulserIc, StockStatus};
use crate::driver::SwitchingScheme;
use crate::driver::SwitchingScheme::{ReturnToZero, TwoLevel};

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
/// for every use in the crate (`compare_drive_topologies` reads them too, #1909).
pub(crate) const CR_INTEGRATED: f64 = 0.85;
pub(crate) const CR_EXTERNAL_FET: f64 = 0.70;

/// The checked five-level scheme with efficiency `cr`, evaluated at compile time: an efficiency
/// outside `[0, 1]` fails the build instead of reaching the catalog.
const fn five_level(cr: f64) -> SwitchingScheme {
    match SwitchingScheme::five_level(cr) {
        Some(scheme) => scheme,
        None => panic!("catalog charge-recycling efficiency outside [0, 1]"),
    }
}

const FIVE_LEVEL_INTEGRATED: SwitchingScheme = five_level(CR_INTEGRATED);
const FIVE_LEVEL_EXTERNAL_FET: SwitchingScheme = five_level(CR_EXTERNAL_FET);
const FIVE_LEVEL_NO_RECYCLING: SwitchingScheme = five_level(0.0);

/// The DigiKey-verified pulser-IC catalog, fixed at compile time.
///
/// `schemes` follow each manufacturer's description (#1875):
/// * HV7355 — "eight-channel, unipolar, high voltage, high-speed pulse generator", "0 to +150V
///   output voltage" (Microchip HV7355 data sheet DS20005896A; microchip.com/en-us/product/HV7355):
///   two levels only.
/// * STHVUP32 — "channels can be programmed as a 3-level output or as a 5-level output", ±100 V
///   (ST STHVUP32 product page, st.com).
/// * MAX14815 — "Octal 5-Level Pulser with T/R Switch and Embedded Beamforming"; its EV kit is
///   "Configurable for Three-Level or Five-Level Mode" (Analog Devices product page, analog.com).
/// * STHV748S — "up to five active output levels with two half bridges", 0 to ±90 V (ST product
///   page, st.com); no recycling between its levels in this model.
/// * MD1715 — "2-channel five-level high-voltage high-speed transmit pulser chip set" with the
///   TC8020 output stage (Microchip MD1715 data sheet).
/// * HV7360 — "Two-or-Three-Level Ultrasound Pulser", 0 to ±100 V (Microchip HV7360 data sheet).
///
/// A bipolar part with a `+V, 0, −V` output stage can also switch `+V ↔ −V` directly, so every
/// bipolar entry lists [`SwitchingScheme::TwoLevel`] too, and every five-level part lists its
/// return-to-zero subset; those two are inferred from the level set, not quoted.
static PULSERS: &[PulserIc] = &[
    PulserIc {
        part_number: "HV7355K6-G",
        vendor: "Microchip",
        channels: 8,
        v_max_v: 150.0,
        i_max_a: 1.5,
        r_on_ohm: 8.0,
        r_on_disch_ohm: 6.0,
        schemes: &[TwoLevel],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 10.0,
        q_g_nc: 20.0,
        v_gate_v: 5.0,
        package: "QFN-56",
        package_size_mm: (8.0, 8.0),
        pitch_mm: 0.4,
        r_th_ja_k_per_w: 28.0,
        cost_per_ch_usd: 4.50,
        stock_status: StockStatus::Active,
        supplies: &[150.0, 5.0, 3.3],
        i_supply_per_ch_ma: 2.5,
        pattern_memory: false,
    },
    PulserIc {
        part_number: "STHVUP32",
        vendor: "STMicroelectronics",
        channels: 32,
        v_max_v: 100.0,
        i_max_a: 1.8,
        r_on_ohm: 5.0,
        r_on_disch_ohm: 4.0,
        schemes: &[TwoLevel, ReturnToZero, FIVE_LEVEL_INTEGRATED],
        tr_switch: false,
        beamforming_mem: Some(32 * 1024),
        f_max_mhz: 15.0,
        q_g_nc: 35.0,
        v_gate_v: 3.3,
        package: "BGA-289",
        package_size_mm: (16.0, 16.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 18.0,
        cost_per_ch_usd: 3.20,
        stock_status: StockStatus::Active,
        supplies: &[100.0, -100.0, 3.3, 1.8],
        i_supply_per_ch_ma: 3.0,
        pattern_memory: true,
    },
    PulserIc {
        part_number: "MAX14815",
        vendor: "Analog Devices",
        channels: 8,
        v_max_v: 200.0,
        i_max_a: 2.0,
        r_on_ohm: 4.5,
        r_on_disch_ohm: 3.5,
        schemes: &[TwoLevel, ReturnToZero, FIVE_LEVEL_INTEGRATED],
        tr_switch: true,
        beamforming_mem: Some(8 * 4096),
        f_max_mhz: 20.0,
        q_g_nc: 25.0,
        v_gate_v: 3.3,
        package: "WLP-81",
        package_size_mm: (5.5, 5.5),
        pitch_mm: 0.4,
        r_th_ja_k_per_w: 22.0,
        cost_per_ch_usd: 5.80,
        stock_status: StockStatus::Active,
        supplies: &[200.0, 3.3, 1.8],
        i_supply_per_ch_ma: 4.0,
        pattern_memory: true,
    },
    PulserIc {
        part_number: "STHV748S",
        vendor: "STMicroelectronics",
        channels: 4,
        v_max_v: 90.0,
        i_max_a: 2.0,
        r_on_ohm: 3.5,
        r_on_disch_ohm: 2.5,
        schemes: &[TwoLevel, ReturnToZero, FIVE_LEVEL_NO_RECYCLING],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 20.0,
        q_g_nc: 30.0,
        v_gate_v: 3.3,
        package: "QFN-48",
        package_size_mm: (7.0, 7.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 24.0,
        cost_per_ch_usd: 2.80,
        stock_status: StockStatus::Active,
        supplies: &[90.0, 3.3],
        i_supply_per_ch_ma: 3.0,
        pattern_memory: false,
    },
    PulserIc {
        part_number: "MD1715",
        vendor: "Microchip",
        channels: 2,
        v_max_v: 200.0,
        i_max_a: 3.5,
        r_on_ohm: 0.5,
        r_on_disch_ohm: 0.5,
        schemes: &[TwoLevel, ReturnToZero, FIVE_LEVEL_EXTERNAL_FET],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 7.0,
        q_g_nc: 50.0,
        v_gate_v: 12.0,
        package: "QFN-28",
        package_size_mm: (5.0, 5.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 30.0,
        cost_per_ch_usd: 2.50,
        stock_status: StockStatus::Active,
        supplies: &[200.0, 12.0, 5.0],
        i_supply_per_ch_ma: 8.0,
        pattern_memory: false,
    },
    PulserIc {
        part_number: "HV7360",
        vendor: "Microchip",
        channels: 1,
        v_max_v: 100.0,
        i_max_a: 2.5,
        r_on_ohm: 3.0,
        r_on_disch_ohm: 2.0,
        schemes: &[TwoLevel, ReturnToZero],
        tr_switch: false,
        beamforming_mem: None,
        f_max_mhz: 20.0,
        q_g_nc: 15.0,
        v_gate_v: 5.0,
        package: "QFN-16",
        package_size_mm: (3.0, 3.0),
        pitch_mm: 0.5,
        r_th_ja_k_per_w: 40.0,
        cost_per_ch_usd: 4.00,
        stock_status: StockStatus::Active,
        supplies: &[100.0, 5.0],
        i_supply_per_ch_ma: 2.0,
        pattern_memory: false,
    },
];
