//! Unit tests for the cavitation threshold family, one sibling module per
//! criterion group. Shared physical inputs live here.

use super::*;
use kwavers_core::constants::cavitation::{SURFACE_TENSION_WATER, VAPOR_PRESSURE_WATER};
use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;

mod incubation;
mod selection;
mod static_criteria;

// Physical constants for a 5 μm air bubble in water at 20°C
const SIGMA: f64 = SURFACE_TENSION_WATER; // 0.0728 N/m (cavitation::SURFACE_TENSION_WATER)
const R0: f64 = 5e-6; // m
const P0: f64 = ATMOSPHERIC_PRESSURE; // Pa (1 atm)
const PV: f64 = VAPOR_PRESSURE_WATER; // 2339.0 Pa (cavitation::VAPOR_PRESSURE_WATER)

// ------------------------------------------------------------------
// Incubation-time criterion (Petrov et al. 2026) — article-pinned tests
//
// Article inputs (its §3.1): P₀ = 101.3 kPa, σ = 0.0725 N/m,
// ρ = 998 kg/m³, κ = 4/3, α = 1/2. Digitized figure values carry the
// reading uncertainties stated in the validation report (≈ ±0.21 MPa
// for Fig. 1 markers; ≈ ±3 % for Fig. 2 curves away from the spike
// band); tolerances below are set from those.
// ------------------------------------------------------------------

const ART_P0: f64 = 101.3e3;
const ART_SIGMA: f64 = 0.0725;
const ART_RHO: f64 = 998.0;
const ART_KAPPA: f64 = 4.0 / 3.0;
