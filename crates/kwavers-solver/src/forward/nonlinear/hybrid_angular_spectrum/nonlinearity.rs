//! Nonlinear operator using Burgers equation
//!
//! Reference: Hamilton & Blackstock (1998) "Nonlinear Acoustics"

use super::HASConfig;
use kwavers_core::error::KwaversResult;
use leto::Array3;

/// Nonlinear operator for Burgers equation
#[derive(Debug)]
pub struct HybridAsNonlinearOperator {
    beta: f64,
    c0: f64,
    rho0: f64,
    grid_dz: f64,
}

impl HybridAsNonlinearOperator {
    /// Create new nonlinear operator using `config.dz` as the axial grid spacing.
    #[must_use]
    pub fn new(config: &HASConfig) -> Self {
        Self::with_grid_dz(config, config.dz)
    }

    /// Create new nonlinear operator using an explicit axial grid spacing `grid_dz`.
    ///
    /// Decoupling the axial finite-difference spacing (`grid_dz`) from the
    /// propagation march step (`dz`) ensures the nonlinear increment scales
    /// with `dz` instead of cancelling out (`#1415`).
    #[must_use]
    pub fn with_grid_dz(config: &HASConfig, grid_dz: f64) -> Self {
        // Convert B/A to β = 1 + B/(2A) (Hamilton & Blackstock 1998 §2.3.2 eq. 2.3.10)
        Self {
            beta: 1.0 + config.nonlinearity / 2.0,
            c0: config.sound_speed,
            rho0: config.density,
            grid_dz,
        }
    }

    /// Apply nonlinear step
    ///
    /// Solves the lossless Burgers equation in the spatial domain:
    ///
    /// ```text
    /// ∂p/∂z = (β / (ρ₀c₀³)) · p · ∂p/∂τ
    /// ```
    ///
    /// For a forward-propagating plane wave ∂p/∂τ ≈ ∂p/∂t ≈ −c₀ · ∂p/∂z,
    /// giving the spatial update rule:
    ///
    /// ```text
    /// Δp = −(β · Δz / (ρ₀c₀²)) · p · ∂p/∂z
    /// ```
    ///
    /// Reference: Hamilton & Blackstock (1998) §4.2.1, eq. (4.2.3).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn apply(&self, pressure: &Array3<f64>, dz: f64) -> KwaversResult<Array3<f64>> {
        let mut result = pressure.clone();

        // Coefficient for nonlinear term: −β·Δz / (ρ₀c₀³)
        // (the c₀ factor below converts ∂p/∂z → ∂p/∂τ via the plane-wave
        // approximation ∂p/∂τ ≈ −c₀·∂p/∂z, giving net factor −β·Δz/(ρ₀c₀²))
        let coeff = -self.beta * dz / (self.rho0 * self.c0 * self.c0 * self.c0);
        let fd_dz = self.grid_dz;
        let nz = pressure.shape()[2];

        // Apply nonlinear correction using characteristic method
        for ([i, j, k], val) in pressure.indexed_iter() {
            let dp_dz = if k < nz - 1 {
                (pressure[[i, j, k + 1]] - val) / fd_dz
            } else if k > 0 {
                (val - pressure[[i, j, k - 1]]) / fd_dz
            } else {
                0.0
            };

            let nonlinear_term = coeff * val * self.c0 * dp_dz;
            result[[i, j, k]] = val + nonlinear_term;
        }

        Ok(result)
    }

    /// Apply the nonlinear Burgers step to the real acoustic pressure component
    /// of a complex phasor field, preserving the imaginary quadrature component.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn apply_complex(
        &self,
        pressure: &Array3<apollo::Complex64>,
        dz: f64,
    ) -> KwaversResult<Array3<apollo::Complex64>> {
        let mut result = pressure.clone();
        let coeff = -self.beta * dz / (self.rho0 * self.c0 * self.c0 * self.c0);
        let fd_dz = self.grid_dz;
        let nz = pressure.shape()[2];

        for ([i, j, k], val) in pressure.indexed_iter() {
            let dp_dz = if k < nz - 1 {
                (pressure[[i, j, k + 1]].re - val.re) / fd_dz
            } else if k > 0 {
                (val.re - pressure[[i, j, k - 1]].re) / fd_dz
            } else {
                0.0
            };

            let nonlinear_term = coeff * val.re * self.c0 * dp_dz;
            result[[i, j, k]] = apollo::Complex64::new(val.re + nonlinear_term, val.im);
        }

        Ok(result)
    }
}
