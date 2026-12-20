//! DigiKey-sourced component database for HV ultrasound transducer drivers.
//!
//! Provides parametric data for modern in-stock HV pulser ICs, enabling the
//! co-optimiser to compare alternative component selections and optimise the
//! driver topology against cost, power, thermal, and routing constraints.
//!
//! # Component tiers
//!
//! | Part | Channels | Output range (max Vpp) | Topology | DigiKey status 2026 |
//! |---|---|---|---|---|
//! | HV7355 (Microchip) | 8 | 0 to +150 V (150) | 2-level unipolar | ✓ current design target |
//! | STHVUP32 (ST) | 32 | ±100 V (200) | 3/5-level + beamformer + T/R | ✓ stocked |
//! | MAX14815 (Analog) | 8 | ±100 V (200) | 5-level + T/R | ✓ stocked evaluation |
//! | STHV748S (ST) | 4 | ±90 V (180) | 3/5-level + T/R | ✓ stocked |
//! | MD1715 (Microchip) | 2 | ±100 V (200) | 5-level + TC8020 FETs | ✓ evaluation |
//! | HV7360 (Microchip) | 1 | ±100 V (200) | 2/3-level | ✓ stocked |
//!
//! Every output range is a [`crate::VoltageRange`] (rails referred to ground), and a drive's
//! peak-to-peak swing is placed inside it for its waveform before any comparison (#1909).
//!
//! Evidence tier: parametric data from manufacturer datasheets verified against
//! DigiKey stock availability; value-semantic unit tests ground the comparison
//! scores against hand-computed reference values.
//!
//! # Slice layout
//!
//! Carved by **role**. Plain backticks name the slice-private submodules; the public
//! items each hosts stay clickable.
//! * `pulser_ic` — the [`PulserIc`] datasheet record, the [`StockStatus`] enum, and the derived
//!   per-IC property accessors.
//! * `catalog` — the static pulser-IC table behind [`available_pulsers`].
//! * `dcdc` — the [`DcDcModule`] HV-bias-rail converter record + its static table
//!   ([`available_dcdc_modules`]).
//! * `compare` — [`PulserComparison`], [`compare_pulsers`], and the 96-channel recommendation.
//!
//! The datasheet tables are compile-time `static` slices (every field is `&'static str` / scalar /
//! `&'static [f64]`), so `available_pulsers`/`available_dcdc_modules` return `&'static [_]` with **no
//! per-call heap allocation** — the const/zero-cost form for analytically-fixed data.

mod catalog;
mod compare;
mod dcdc;
mod pulser_ic;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_current;
#[cfg(test)]
mod tests_ratings;

pub use catalog::{available_pulsers, find_pulser};
pub(crate) use catalog::{
    names_charge_recycling_ic, FIVE_LEVEL_EXTERNAL_FET, FIVE_LEVEL_INTEGRATED,
};
pub use compare::{
    compare_pulsers, compare_pulsers_at_levels, compare_pulsers_with_dwell,
    recommend_96ch_architecture, PulserComparison,
};
pub use dcdc::{available_dcdc_modules, DcDcModule};
pub use pulser_ic::{
    board_area_per_n_channels_mm2, decoupling_per_ch_uf, output_pin_capacitance_pf, pkg_area_mm2,
    signal_pins_per_ch, supply_pins_per_ch, CurrentRating, DriveMode, PulserIc, StockStatus,
};
