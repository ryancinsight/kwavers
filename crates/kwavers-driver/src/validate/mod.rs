//! Whole-design **physics validation**: aggregate the per-domain models (ampacity, dielectric,
//! thermal, manufacturability) into a single pass/fail report with quantified margins, so a design
//! is signed off against analytical limits rather than eyeballed from a dashboard. Each [`Check`]
//! carries its measured value, its limit, and the signed headroom; [`PhysicsReport::all_pass`] is the
//! gate.
//!
//! # Slice layout
//!
//! Carved by **role**. Plain backticks name the slice-private submodules; the public
//! items each hosts stay clickable.
//! * `check` — the [`Check`] / [`PhysicsReport`] primitives (measured value vs limit + signed margin).
//! * `board_checks` — board-geometry physics checks: HV creepage ([`min_hv_spacing_mm`]), ampacity
//!   headroom ([`worst_ampacity_margin_mm`]), the shared [`core_checks`], the [`ViaCensus`] /
//!   [`via_census`] HDI tally, [`microvia_aspect_check`], and net length / [`group_skew_mm`].
//! * `kwavers_beam` — the driver→transducer beam-validation seam: the typed [`KwaversBeamStep`] the
//!   `kwavers-transducer` simulator consumes, [`manifest_to_kwavers_beam_step`], the
//!   [`KwaversBeamValidation`] prediction set, and [`validate_against_budget`].
//! * `pulser_edges` — [`pulser_edge_checks`], the edge-settling check and current-limited flag
//!   both kwavers-side reports carry (#1920).
//! * `transmission_line` — λ/10 trace-length check ([`check_transmission_line_lengths`],
//!   [`transmission_line_threshold_mm`], [`TransmissionLineViolation`]). Covers PCB design
//!   article mistake #7: traces that exceed λ/10 behave as antennas and require controlled
//!   impedance / termination.
//!
//! Kwavers safety bounds, `Check` names, water Z₀, and SI-prefix scalars are the single source of
//! truth in [`crate::ssot`]; the sub-files import them from there.

mod beam_report;
mod board_checks;
mod check;
mod kwavers_beam;
mod pulser_edges;
mod transmission_line;

#[cfg(test)]
mod tests;

pub use beam_report::{BeamCheck, BeamReport};
pub use board_checks::{
    core_checks, group_skew_mm, microvia_aspect_check, min_hv_spacing_mm, net_length_mm,
    via_census, worst_ampacity_margin_mm, ViaCensus,
};
pub use check::{Check, PhysicsReport};
pub use kwavers_beam::{
    manifest_to_kwavers_beam_step, validate_against_budget, KwaversBeamStep, KwaversBeamValidation,
};
pub use pulser_edges::pulser_edge_checks;
pub use transmission_line::{
    check_transmission_line_lengths, transmission_line_threshold_mm, TransmissionLineViolation,
};
