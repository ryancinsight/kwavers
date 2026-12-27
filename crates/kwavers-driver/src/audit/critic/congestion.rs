//! Congestion-field utilities for placement feedback, delegating to [`electra_board::audit::critic`].

pub use electra_board::audit::critic::{rasterize_hotspots, rasterize_hotspots_radius};

use crate::audit::fault_report::FaultReport;
use crate::geom::GridSpec;
use crate::place::CongestionField;

/// Build a weakness field directly from an adversarial audit report's hotspots.
#[must_use]
pub fn weakness_field(report: &FaultReport, spec: GridSpec, weight: f64) -> CongestionField {
    electra_board::audit::weakness_field(&report.to_electra(), spec, weight)
}
