//! `ConservationChecker` — initialization, per-step verification, and reset.

use std::collections::HashMap;

use aequitas::systems::si::quantities::Dimensionless;
use leto::Array3;
use log::{debug, warn};

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;

use super::types::{AnalysisConservationLaw, ConservationResult, ConservedQuantity};

#[derive(Debug)]
struct Baseline {
    integral: f64,
    sum: f64,
    l1_sum: f64,
}

/// Conservation law checker for multiphysics simulations.
#[derive(Debug)]
pub struct ConservationChecker {
    /// Initial conserved quantities (keyed by field name).
    initial_quantities: HashMap<String, Baseline>,
    /// Relative error tolerance.
    tolerance: Dimensionless,
    /// Grid for volume-element computation.
    grid: Grid,
    /// Number of checks performed.
    pub(super) check_count: u64,
    /// Enable verbose diagnostic output.
    verbose: bool,
}

impl ConservationChecker {
    /// Create a new conservation checker.
    ///
    /// # Arguments
    /// * `grid`      — Computational grid.
    /// * `tolerance` — Finite nonnegative relative error tolerance (typical: `1e-6`).
    pub fn new(grid: Grid, tolerance: f64) -> Self {
        Self {
            initial_quantities: HashMap::new(),
            tolerance: Dimensionless::from_base(tolerance),
            grid,
            check_count: 0,
            verbose: false,
        }
    }

    /// Initialize conservation checker with baseline field integrals.
    ///
    /// Establishes reference values for all named fields. Call once at
    /// simulation start before the first `check`.
    ///
    /// # Errors
    /// Returns an error for invalid grid volume or tolerance, nonfinite field
    /// values, or overflow in baseline sums or integrals.
    pub fn initialize(
        &mut self,
        fields: &HashMap<String, Array3<f64>>,
        field_names: &[&str],
    ) -> KwaversResult<HashMap<String, ConservedQuantity>> {
        let volume = self.validate_parameters()?;
        let mut baselines = HashMap::new();
        let mut quantities = HashMap::new();

        for &name in field_names {
            if let Some(field) = fields.get(name) {
                let (sum, l1_sum, magnitude) =
                    field.iter().fold((0.0, 0.0, 0.0_f64), |(sum, l1, max), v| {
                        let magnitude = v.abs();
                        (sum + v, l1 + magnitude, max.max(magnitude))
                    });
                let integral = sum * volume;
                if !l1_sum.is_finite() || !integral.is_finite() {
                    return Err(invalid_field(name));
                }
                let quantity = ConservedQuantity {
                    name: name.to_string(),
                    integral,
                    magnitude,
                    time: 0.0,
                };
                quantities.insert(name.to_string(), quantity);
                baselines.insert(
                    name.to_string(),
                    Baseline {
                        integral,
                        sum,
                        l1_sum,
                    },
                );
            }
        }

        self.initial_quantities = baselines;
        if self.verbose {
            debug!(
                "Conservation checker initialized with {} fields",
                field_names.len()
            );
        }

        Ok(quantities)
    }

    /// Verify conservation laws against baseline integrals.
    ///
    /// Normalize the absolute integral drift by the initial net integral
    /// magnitude. If cancellation makes the net integral negligible, use the
    /// initial absolute integral as the scale. Cell volume cancels in both
    /// ratios. Unscaled drift and overflow report the largest finite error; positive
    /// underflow reports the smallest positive value. Missing fields are skipped.
    ///
    /// # Errors
    /// Returns an error for invalid grid volume or tolerance, nonfinite field
    /// values, or overflow in the signed sum or reported absolute quantities.
    pub fn check(
        &mut self,
        fields: &HashMap<String, Array3<f64>>,
        _time: f64,
    ) -> KwaversResult<HashMap<String, ConservationResult>> {
        let volume = self.validate_parameters()?;
        let tolerance = self.tolerance.into_base();
        let mut results = HashMap::new();

        for (name, initial) in &self.initial_quantities {
            if let Some(field) = fields.get(name) {
                let current_sum = field.iter().sum::<f64>();
                let current_integral = current_sum * volume;
                let delta = (current_sum - initial.sum).abs();
                let absolute_change = if delta.is_finite() {
                    delta * volume
                } else {
                    (current_integral - initial.integral).abs()
                };
                if !current_integral.is_finite() || !absolute_change.is_finite() {
                    return Err(invalid_field(name));
                }
                let net_scale = initial.sum.abs();
                // Compare dimensionless scales so the fallback is independent of
                // field units and voxel size.
                let scale = if net_scale <= 1e-15 * initial.l1_sum {
                    initial.l1_sum
                } else {
                    net_scale
                };
                let relative_error = if delta == 0.0 {
                    0.0
                } else if scale == 0.0 {
                    f64::MAX
                } else if delta.is_finite() {
                    // Keep positive drift observable even when division underflows.
                    (delta / scale).max(f64::from_bits(1))
                } else {
                    // The subtraction could overflow before division even
                    // when the normalized error itself is representable.
                    (current_sum / scale - initial.sum / scale).abs()
                }
                .min(f64::MAX);

                let passed = relative_error < f64::MAX && relative_error <= tolerance;
                let error_message = if !passed {
                    Some(format!(
                        "Conservation violation for {}: relative error {:.3e} (tolerance {:.3e}; saturated errors always fail)",
                        name, relative_error, tolerance
                    ))
                } else {
                    None
                };

                let result = ConservationResult {
                    law: Self::infer_law_from_name(name),
                    initial_value: initial.integral,
                    current_value: current_integral,
                    absolute_change,
                    relative_error,
                    tolerance,
                    passed,
                    error_message: error_message.clone(),
                };

                results.insert(name.clone(), result);

                if self.verbose {
                    if let Some(msg) = error_message.as_ref() {
                        warn!("{}", msg);
                    }
                }
            }
        }

        self.check_count += 1;
        Ok(results)
    }

    /// Return number of `check` calls performed since construction or `reset`.
    pub fn check_count(&self) -> u64 {
        self.check_count
    }

    /// Reset checker to initial state (clears baselines and count).
    pub fn reset(&mut self) {
        self.initial_quantities.clear();
        self.check_count = 0;
    }

    /// Enable or disable verbose diagnostic warnings.
    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    fn validate_parameters(&self) -> KwaversResult<f64> {
        let volume = self.grid.cell_volume();
        let tolerance = self.tolerance.into_base();
        if !volume.is_finite() || volume <= 0.0 || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(KwaversError::InvalidInput(
                "conservation checking requires finite positive cell volume and finite nonnegative tolerance".to_string(),
            ));
        }
        Ok(volume)
    }

    /// Infer `AnalysisConservationLaw` from a field name by keyword matching.
    pub(super) fn infer_law_from_name(name: &str) -> AnalysisConservationLaw {
        let lower = name.to_lowercase();
        if lower.contains("mass") || lower.contains("rho") || lower.contains("density") {
            AnalysisConservationLaw::Mass
        } else if lower.contains("momentum") || lower.contains("velocity") {
            AnalysisConservationLaw::Momentum
        } else if lower.contains("energy") || lower.contains("thermal") {
            AnalysisConservationLaw::Energy
        } else {
            AnalysisConservationLaw::Charge
        }
    }
}

fn invalid_field(name: &str) -> KwaversError {
    KwaversError::InvalidInput(format!(
        "conservation field {name} is nonfinite or its reduction overflowed"
    ))
}
