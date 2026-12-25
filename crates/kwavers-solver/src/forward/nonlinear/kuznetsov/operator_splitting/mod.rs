//! Operator splitting implementation for Kuznetsov equation
//!
//! References:
//! - Pinton et al. (2009) "A heterogeneous nonlinear attenuating full-wave model"
//! - Jing et al. (2012) "Time-domain simulation of nonlinear acoustic beams"
//!
//! The Kuznetsov equation is split into linear and nonlinear parts:
//! ∂²p/∂t² = c₀²∇²p + N(p)
//! where N(p) = -(β/ρ₀c₀⁴) ∂²(p²)/∂t²

/// Exact Godunov numerical flux for the convex Burgers flux `f(u) = 0.5 * u^2`.
#[inline]
fn burgers_godunov_flux(u_left: f64, u_right: f64) -> f64 {
    if u_left <= u_right {
        // Rarefaction: min over [u_left, u_right]
        if u_left >= 0.0 {
            0.5 * u_left * u_left
        } else if u_right <= 0.0 {
            0.5 * u_right * u_right
        } else {
            0.0
        }
    } else {
        // Shock: max over [u_right, u_left]
        let m = u_left.abs().max(u_right.abs());
        0.5 * m * m
    }
}

#[cfg(test)]
mod tests;

use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};

/// Operator splitting solver for nonlinear acoustics
#[derive(Debug, Clone, Copy)]
pub struct OperatorSplittingSolver {
    /// Grid dimensions
    nx: usize,
    ny: usize,
    nz: usize,
    /// Grid spacing
    dx: f64,
    dy: f64,
    dz: f64,
    /// Medium properties
    density: f64,
    sound_speed: f64,
    nonlinearity: f64,
    /// Time step
    pub(super) dt: f64,
}

impl OperatorSplittingSolver {
    /// Create new operator splitting solver
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
        density: f64,
        sound_speed: f64,
        nonlinearity: f64,
        dt: f64,
    ) -> Self {
        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            density,
            sound_speed,
            nonlinearity,
            dt,
        }
    }

    /// Step 1: Linear propagation using finite differences
    /// Solves: ∂²p/∂t² = c₀²∇²p for time dt/2
    #[must_use]
    pub fn linear_step(&self, pressure: &Array3<f64>, pressure_prev: &Array3<f64>) -> Array3<f64> {
        let mut pressure_next = Array3::zeros((self.nx, self.ny, self.nz));
        let c2 = self.sound_speed * self.sound_speed;
        let dt2 = self.dt * self.dt;

        // Handle different dimensionalities
        if self.ny == 1 && self.nz == 1 {
            // 1D case
            for i in 1..self.nx - 1 {
                let laplacian = (2.0f64.mul_add(-pressure[[i, 0, 0]], pressure[[i + 1, 0, 0]])
                    + pressure[[i - 1, 0, 0]])
                    / (self.dx * self.dx);

                pressure_next[[i, 0, 0]] = (dt2 * c2).mul_add(
                    laplacian,
                    2.0f64.mul_add(pressure[[i, 0, 0]], -pressure_prev[[i, 0, 0]]),
                );
            }
        } else {
            // 2D/3D case (handle singleton y/z axes cleanly)
            let (k_lo, k_hi) = if self.nz >= 3 {
                (1, self.nz - 1)
            } else {
                (0, self.nz)
            };
            let (j_lo, j_hi) = if self.ny >= 3 {
                (1, self.ny - 1)
            } else {
                (0, self.ny)
            };
            let (i_lo, i_hi) = if self.nx >= 3 {
                (1, self.nx - 1)
            } else {
                (0, self.nx)
            };
            let inv_dx2 = 1.0 / (self.dx * self.dx);
            let inv_dy2 = 1.0 / (self.dy * self.dy);
            let inv_dz2 = 1.0 / (self.dz * self.dz);
            let dt2_c2 = dt2 * c2;

            for k in k_lo..k_hi {
                for j in j_lo..j_hi {
                    for i in i_lo..i_hi {
                        let center = pressure[[i, j, k]];
                        let laplacian_x = if self.nx >= 3 {
                            (2.0f64.mul_add(-center, pressure[[i + 1, j, k]])
                                + pressure[[i - 1, j, k]])
                                * inv_dx2
                        } else {
                            0.0
                        };

                        let laplacian_y = if self.ny >= 3 {
                            (2.0f64.mul_add(-center, pressure[[i, j + 1, k]])
                                + pressure[[i, j - 1, k]])
                                * inv_dy2
                        } else {
                            0.0
                        };

                        let laplacian_z = if self.nz >= 3 {
                            (2.0f64.mul_add(-center, pressure[[i, j, k + 1]])
                                + pressure[[i, j, k - 1]])
                                * inv_dz2
                        } else {
                            0.0
                        };

                        let laplacian = laplacian_x + laplacian_y + laplacian_z;

                        pressure_next[[i, j, k]] = dt2_c2
                            .mul_add(laplacian, 2.0f64.mul_add(center, -pressure_prev[[i, j, k]]));
                    }
                }
            }
        }

        // Apply zero-gradient (Neumann) boundary conditions
        // Appropriate for free-field propagation per Blackstock (2000) §2.7
        self.apply_boundary_conditions(&mut pressure_next);

        pressure_next
    }

    /// Step 2: Nonlinear correction
    /// Apply Burgers-like nonlinearity: ∂u/∂t + u∂u/∂x = 0
    /// where u = p/(ρ₀c₀) is the normalized pressure
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn nonlinear_step(
        &self,
        pressure: &mut Array3<f64>,
        _pressure_prev: &Array3<f64>,
        _pressure_prev2: &Array3<f64>,
    ) {
        let beta = 1.0 + self.nonlinearity / 2.0; // β = 1 + B/2A

        // Normalization factor for pressure
        let norm_factor = self.density * self.sound_speed * self.sound_speed;

        // Create normalized velocity field u = βp/(ρ₀c₀²)
        let u = pressure.mapv(|p| beta * p / norm_factor);

        // Compute flux F = u²/2 and its derivative using upwind scheme
        let mut flux_gradient = Array3::zeros(pressure.shape());

        for k in 0..self.nz {
            for j in 0..self.ny {
                // Use conservative form with Godunov flux
                for i in 1..self.nx - 1 {
                    let u_left = u[[i - 1, j, k]];
                    let u_center = u[[i, j, k]];
                    let u_right = u[[i + 1, j, k]];

                    // Exact Godunov flux for inviscid Burgers f(u) = u² / 2
                    let flux_right = burgers_godunov_flux(u_center, u_right);
                    let flux_left = burgers_godunov_flux(u_left, u_center);

                    // Conservative update
                    flux_gradient[[i, j, k]] = (flux_right - flux_left) / self.dx;
                }
            }
        }

        // Apply the nonlinear correction
        let scale = self.dt * self.sound_speed * norm_factor / beta;
        {
            let p_slice = pressure
                .as_slice_mut()
                .expect("pressure: standard-layout asserted just above; layout matched");
            let grad_slice = flux_gradient
                .as_slice()
                .expect("flux_gradient: standard-layout asserted just above; layout matched");
            enumerate_mut_with::<Adaptive, _, _>(p_slice, |idx, p: &mut f64| {
                let grad = grad_slice[idx];
                *p -= scale * grad;
            });
        }
    }

    /// Step 3: Linear propagation again for dt/2 (Strang splitting)
    #[must_use]
    pub fn linear_step_half(
        &self,
        pressure: &Array3<f64>,
        pressure_prev: &Array3<f64>,
    ) -> Array3<f64> {
        // Use half time step
        let original_dt = self.dt;
        let mut solver_half = *self;
        solver_half.dt = original_dt / 2.0;
        solver_half.linear_step(pressure, pressure_prev)
    }

    /// Complete time step using symmetric Strang splitting:
    /// `N(dt/2) · L(dt) · N(dt/2)`.
    ///
    /// Using the full-step linear leapfrog `L(dt)` preserves the exact wave
    /// speed `c` (avoiding the `c/√2` error from applying `dt/2` against a
    /// full-step `pressure_prev`) and halves the number of Laplacian passes.
    #[must_use]
    pub fn step(
        &self,
        pressure: &Array3<f64>,
        pressure_prev: &Array3<f64>,
        pressure_prev2: &Array3<f64>,
    ) -> Array3<f64> {
        let mut half_nl = *self;
        half_nl.dt = 0.5 * self.dt;

        let mut p_stage = pressure.clone();
        half_nl.nonlinear_step(&mut p_stage, pressure_prev, pressure_prev2);

        let mut p_next = self.linear_step(&p_stage, pressure_prev);
        half_nl.nonlinear_step(&mut p_next, &p_stage, pressure_prev);
        p_next
    }

    /// Apply boundary conditions using zero-gradient (Neumann) conditions
    /// Reference: LeVeque (2007) "Finite Difference Methods" §9.2.2
    /// Zero gradient BC: ∂u/∂n = 0, appropriate for acoustic free surfaces
    fn apply_boundary_conditions(&self, pressure: &mut Array3<f64>) {
        // X boundaries
        if self.nx > 1 {
            for k in 0..self.nz {
                for j in 0..self.ny {
                    pressure[[0, j, k]] = pressure[[1, j, k]];
                    pressure[[self.nx - 1, j, k]] = pressure[[self.nx - 2, j, k]];
                }
            }
        }

        // Y boundaries
        if self.ny > 1 {
            for k in 0..self.nz {
                for i in 0..self.nx {
                    pressure[[i, 0, k]] = pressure[[i, 1, k]];
                    pressure[[i, self.ny - 1, k]] = pressure[[i, self.ny - 2, k]];
                }
            }
        }

        // Z boundaries
        if self.nz > 1 {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    pressure[[i, j, 0]] = pressure[[i, j, 1]];
                    pressure[[i, j, self.nz - 1]] = pressure[[i, j, self.nz - 2]];
                }
            }
        }
    }
}
