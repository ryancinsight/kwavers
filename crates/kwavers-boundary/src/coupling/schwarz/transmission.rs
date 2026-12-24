//! `apply_transmission` — Schwarz transmission-condition dispatcher across
//! the four canonical branches (Dirichlet / Neumann / Robin / Optimized).

use leto::{Array3, ArrayViewMut3};

use super::SchwarzBoundary;
use crate::coupling::types::BoundaryTransmissionCondition;

impl SchwarzBoundary {
    /// Apply transmission condition.
    ///
    /// # Arguments
    ///
    /// * `interface_field` - Field values at the interface (mutable)
    /// * `neighbor_field` - Field values from neighboring subdomain
    ///
    /// # Algorithm
    ///
    /// Applies the configured transmission condition:
    ///
    /// - **Dirichlet**: Copy neighbor values to interface.
    /// - **Neumann**: Match normal gradients via correction.
    /// - **Robin**: Blend values and gradients with Robin parameters.
    /// - **Optimized**: Apply relaxation-weighted update.
    /// Apply transmission condition with explicit unit spacing (`dx = 1.0`).
    pub fn apply_transmission(
        &self,
        interface_field: &mut ArrayViewMut3<f64>,
        neighbor_field: &Array3<f64>,
    ) {
        self.apply_transmission_with_spacing(interface_field, neighbor_field, 1.0);
    }

    /// Apply transmission condition using the physical normal grid spacing `dx` [m].
    pub fn apply_transmission_with_spacing(
        &self,
        interface_field: &mut ArrayViewMut3<f64>,
        neighbor_field: &Array3<f64>,
        dx: f64,
    ) {
        match self.transmission_condition {
            BoundaryTransmissionCondition::Dirichlet => {
                // Direct copying: u_interface = u_neighbor
                let [nx, ny, nz] = interface_field.shape();
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz {
                            interface_field[[i, j, k]] = neighbor_field[[i, j, k]];
                        }
                    }
                }
            }
            BoundaryTransmissionCondition::Neumann => {
                // Neumann flux continuity: ∂u₁/∂n = ∂u₂/∂n
                // Δu = Δx * (grad_neighbor - grad_interface) / 2
                let [nx, ny, nz] = interface_field.shape();
                let interface_snapshot = interface_field.as_view().to_contiguous();

                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz {
                            let grad_interface =
                                Self::compute_normal_gradient(&interface_snapshot, i, j, k, dx);
                            let grad_neighbor =
                                Self::compute_normal_gradient(neighbor_field, i, j, k, dx);

                            let correction = (grad_neighbor - grad_interface) * (0.5 * dx);
                            interface_field[[i, j, k]] += correction;
                        }
                    }
                }
            }
            BoundaryTransmissionCondition::Robin { alpha, beta } => {
                // Robin transmission condition: ∂u/∂n + α·u = β
                // Fixed point: u_target = (β - ∂u_neighbor/∂n) / α
                // Relaxed update: u_new = (1 - θ)·u_interface + θ·u_target
                let [nx, ny, nz] = interface_field.shape();

                if alpha.abs() < 1e-12 {
                    // α ≈ 0: degenerate case → leaves field unchanged (avoids division by zero).
                    return;
                }

                let theta = self.relaxation_parameter;
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz {
                            let grad_neighbor =
                                Self::compute_normal_gradient(neighbor_field, i, j, k, dx);

                            let u_interface = interface_field[[i, j, k]];
                            let u_target = (beta - grad_neighbor) / alpha;

                            interface_field[[i, j, k]] =
                                (1.0 - theta).mul_add(u_interface, theta * u_target);
                        }
                    }
                }
            }
            BoundaryTransmissionCondition::Optimized => {
                // Optimized Schwarz with relaxation.
                // u_new = (1−θ)·u_old + θ·u_neighbor.
                let [nx, ny, nz] = interface_field.shape();
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz {
                            let current = interface_field[[i, j, k]];
                            let neighbor = neighbor_field[[i, j, k]];
                            interface_field[[i, j, k]] = (1.0 - self.relaxation_parameter)
                                .mul_add(current, self.relaxation_parameter * neighbor);
                        }
                    }
                }
            }
        }
    }
}
