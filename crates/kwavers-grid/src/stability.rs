//! Stability analysis and CFL conditions
//!
//! This module handles numerical stability calculations for time-stepping.

use crate::structure::Grid;
use kwavers_core::constants::numerical::CFL_SAFETY_FACTOR;

/// Stability calculator for numerical schemes
#[derive(Debug)]
pub struct StabilityCalculator;

impl StabilityCalculator {
    /// Calculate CFL timestep for FDTD scheme
    #[must_use]
    pub fn cfl_timestep_fdtd(grid: &Grid, max_sound_speed: f64) -> f64 {
        let min_dx = grid.min_spacing();
        let dim_factor = (grid.dimensionality as f64).sqrt();

        // For FDTD, CFL condition is dt <= dx / (c * sqrt(dim))
        // We use safety factor for stability
        CFL_SAFETY_FACTOR * min_dx / (max_sound_speed * dim_factor)
    }

    /// Calculate CFL timestep for PSTD scheme
    #[must_use]
    pub fn cfl_timestep_pstd(grid: &Grid, max_sound_speed: f64) -> f64 {
        let min_dx = grid.min_spacing();

        // PSTD has less restrictive CFL condition
        // dt <= dx / (c * pi)
        CFL_SAFETY_FACTOR * min_dx / (max_sound_speed * std::f64::consts::PI)
    }

    /// Calculate CFL timestep for k-space method
    #[must_use]
    pub fn cfl_timestep_kspace(grid: &Grid, max_sound_speed: f64) -> f64 {
        // K-space method stability depends on k_max
        let k_max = std::f64::consts::PI / grid.min_spacing();

        // Stability condition: dt <= 2 / (c * k_max)
        CFL_SAFETY_FACTOR * 2.0 / (max_sound_speed * k_max)
    }

    /// Calculate Courant number for given timestep
    #[must_use]
    pub fn courant_number(grid: &Grid, dt: f64, sound_speed: f64) -> f64 {
        let min_dx = grid.min_spacing();
        sound_speed * dt / min_dx
    }

    /// Check if timestep is stable for FDTD
    pub fn is_stable_fdtd(grid: &Grid, dt: f64, max_sound_speed: f64) -> bool {
        dt <= Self::cfl_timestep_fdtd(grid, max_sound_speed)
    }

    /// Calculate diffusion stability for thermal problems
    #[must_use]
    pub fn diffusion_timestep(grid: &Grid, thermal_diffusivity: f64) -> f64 {
        let min_dx = grid.min_spacing();

        // For 3D diffusion: dt <= dx^2 / (6 * alpha)
        CFL_SAFETY_FACTOR * min_dx.powi(2) / (6.0 * thermal_diffusivity)
    }

    /// Calculate nonlinear stability timestep.
    ///
    /// `b_over_a` is the medium's parameter of nonlinearity B/A (water ≈ 5),
    /// not the coefficient of nonlinearity β = 1 + B/(2A).
    #[must_use]
    pub fn nonlinear_timestep(grid: &Grid, max_sound_speed: f64, b_over_a: f64) -> f64 {
        let linear_dt = Self::cfl_timestep_fdtd(grid, max_sound_speed);

        // Nonlinear effects require smaller timestep
        // Factor depends on B/A parameter
        let nonlinear_factor = 1.0 / (1.0 + b_over_a / 10.0);

        linear_dt * nonlinear_factor
    }

    /// Get recommended timestep for multi-physics simulation.
    ///
    /// `nonlinearity_beta` is the coefficient of nonlinearity
    /// β = 1 + B/(2A) (water ≈ 3.5), as returned by
    /// `AcousticProperties::nonlinearity_coefficient`. It is converted to
    /// B/A = 2(β − 1) before [`Self::nonlinear_timestep`], which takes B/A
    /// (Hamilton & Blackstock 1998, *Nonlinear Acoustics* §2.3, eq. 2.3.10).
    #[must_use]
    pub fn recommended_timestep(
        grid: &Grid,
        max_sound_speed: f64,
        thermal_diffusivity: Option<f64>,
        nonlinearity_beta: Option<f64>,
    ) -> f64 {
        let mut dt = Self::cfl_timestep_fdtd(grid, max_sound_speed);

        if let Some(alpha) = thermal_diffusivity {
            dt = dt.min(Self::diffusion_timestep(grid, alpha));
        }

        if let Some(beta) = nonlinearity_beta {
            let b_over_a = 2.0 * (beta - 1.0);
            dt = dt.min(Self::nonlinear_timestep(grid, max_sound_speed, b_over_a));
        }

        dt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// β = 3.5 (water) is B/A = 5; the nonlinear bound must use B/A = 5.
    #[test]
    fn recommended_timestep_converts_beta_to_b_over_a() {
        let grid = Grid::new(16, 16, 16, 1e-4, 1e-4, 1e-4).expect("grid");
        let c = 1500.0;
        let expected = StabilityCalculator::nonlinear_timestep(&grid, c, 5.0);
        let dt = StabilityCalculator::recommended_timestep(&grid, c, None, Some(3.5));
        assert!(
            (dt - expected).abs() <= 1e-15 * expected,
            "{dt} vs {expected}"
        );
    }
}
