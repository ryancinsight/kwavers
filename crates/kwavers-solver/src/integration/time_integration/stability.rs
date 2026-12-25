//! Stability analysis
//!
//! This module provides stability analysis and CFL condition computation
//! for time integration methods.

use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;

/// Stability analyzer for time integration
#[derive(Debug)]
pub struct StabilityAnalyzer {
    /// Safety factor for CFL condition
    safety_factor: f64,
}

impl StabilityAnalyzer {
    /// Create a new stability analyzer
    #[must_use]
    pub fn new(safety_factor: f64) -> Self {
        Self { safety_factor }
    }

    /// Compute stable time step based on the plugin's [`StabilityConstraints`]
    /// and the CFL condition (#1398).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_stable_dt(
        &self,
        physics: &dyn crate::plugin::Plugin,
        _field: &Array3<f64>,
        grid: &Grid,
    ) -> KwaversResult<f64> {
        let constraints = physics.stability_constraints();
        let max_speed = constraints
            .max_wave_speed
            .unwrap_or(SOUND_SPEED_WATER_SIM)
            .max(1e-10_f64);
        let cfl_limit = constraints.cfl_number.unwrap_or(self.safety_factor);
        let safety = self.safety_factor.min(cfl_limit);

        let dx_min = grid.dx.min(grid.dy).min(grid.dz);
        let mut dt = safety * dx_min / max_speed;

        if let Some(d) = constraints.diffusion_coefficient {
            if d > 0.0 {
                let diffusion_dt = safety * dx_min * dx_min / (2.0 * d);
                dt = dt.min(diffusion_dt);
            }
        }
        if let Some(max_dt) = constraints.max_dt {
            if max_dt > 0.0 {
                dt = dt.min(max_dt);
            }
        }

        Ok(dt)
    }

    /// Compute stable time step based on stability constraints
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_stable_dt_from_constraints(
        &self,
        field: &Array3<f64>,
        grid: &Grid,
        constraints: &std::collections::HashMap<String, f64>,
    ) -> KwaversResult<f64> {
        // Get maximum wave speed from constraints
        let max_speed = constraints
            .get("max_wave_speed")
            .copied()
            .unwrap_or_else(|| {
                // Fallback: estimate from field
                let max_val = field.iter().map(|v| v.abs()).fold(0.0, f64::max);
                max_val.max(SOUND_SPEED_WATER_SIM) // Default sound speed in water
            });

        // Get other constraints if available
        let diffusion_coeff = constraints.get("diffusion_coefficient").copied();

        // Compute CFL-limited time step
        let dx_min = grid.dx.min(grid.dy).min(grid.dz);
        let cfl_dt = self.safety_factor * dx_min / max_speed.max(1e-10);

        // If diffusion is present, also check diffusion stability
        let dt = if let Some(d) = diffusion_coeff {
            let diffusion_dt = self.safety_factor * dx_min * dx_min / (2.0 * d.max(1e-10));
            cfl_dt.min(diffusion_dt)
        } else {
            cfl_dt
        };

        Ok(dt)
    }

    /// Check if a given time step is stable
    pub fn is_stable(&self, dt: f64, max_speed: f64, grid: &Grid) -> bool {
        let dx_min = grid.dx.min(grid.dy).min(grid.dz);
        let cfl_number = max_speed * dt / dx_min;

        cfl_number <= self.safety_factor
    }

    /// Compute CFL number
    pub fn compute_cfl_number(&self, dt: f64, max_speed: f64, grid: &Grid) -> f64 {
        let dx_min = grid.dx.min(grid.dy).min(grid.dz);
        max_speed * dt / dx_min
    }
}

/// CFL condition information
#[derive(Debug, Clone)]
pub struct CFLCondition {
    /// Maximum stable time step
    pub max_dt: f64,
    /// Current CFL number
    pub cfl_number: f64,
    /// Maximum wave speed
    pub max_wave_speed: f64,
    /// Minimum grid spacing
    pub min_dx: f64,
    /// Is the current configuration stable?
    pub is_stable: bool,
}

impl CFLCondition {
    /// Create CFL condition from components
    pub fn new(dt: f64, max_wave_speed: f64, grid: &Grid, safety_factor: f64) -> Self {
        let min_dx = grid.dx.min(grid.dy).min(grid.dz);
        let cfl_number = max_wave_speed * dt / min_dx;
        let max_dt = safety_factor * min_dx / max_wave_speed.max(1e-10);
        let is_stable = cfl_number <= safety_factor;

        Self {
            max_dt,
            cfl_number,
            max_wave_speed,
            min_dx,
            is_stable,
        }
    }

    /// Get a stability report string
    #[must_use]
    pub fn report(&self) -> String {
        format!(
            "CFL Analysis: number={:.3}, max_dt={:.3e}, wave_speed={:.3e}, dx={:.3e}, stable={}",
            self.cfl_number, self.max_dt, self.max_wave_speed, self.min_dx, self.is_stable
        )
    }
}
