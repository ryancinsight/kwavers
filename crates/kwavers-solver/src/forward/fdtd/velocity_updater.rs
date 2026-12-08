//! FDTD velocity field update — extracted from solver.rs for SRP compliance.
//!
//! Contains velocity-related update methods as an `impl FdtdSolver` block:
//! - `update_velocity` (dispatch to staggered or collocated)
//! - `update_velocity_staggered`

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

use crate::forward::lanes::for_each_z_lane;

use leto_ops::Axis;

use super::solver::FdtdSolver;

fn update_velocity_from_gradient(
    velocity: &mut Array3<f64>,
    gradient: &Array3<f64>,
    density: &Array3<f64>,
    dt: f64,
) {
    assert_eq!(
        velocity.shape(),
        gradient.shape(),
        "invariant: FDTD pressure-gradient shape matches velocity field"
    );
    assert_eq!(
        velocity.shape(),
        density.shape(),
        "invariant: FDTD density shape matches velocity field"
    );

    let [_, ny, nz] = velocity.shape();
    if let (Some(velocity_values), Some(gradient_values), Some(density_values)) = (
        velocity.as_slice_mut(),
        gradient.as_slice(),
        density.as_slice(),
    ) {
        for_each_z_lane(
            velocity_values,
            [ny, nz],
            3 * size_of::<f64>(),
            |start, _, _, lane| {
                let inputs = gradient_values[start..start + nz]
                    .iter()
                    .zip(&density_values[start..start + nz]);
                for (velocity_value, (&gradient_value, &rho)) in lane.iter_mut().zip(inputs) {
                    if rho > 1e-9 {
                        *velocity_value -= dt / rho * gradient_value;
                    }
                }
            },
        );
    } else {
        for ((velocity_value, &gradient_value), &rho) in
            velocity.iter_mut().zip(gradient.iter()).zip(density.iter())
        {
            if rho > 1e-9 {
                *velocity_value -= dt / rho * gradient_value;
            }
        }
    }
}

impl FdtdSolver {
    /// K-space corrected velocity update (spectral gradient, dispersion-free).
    ///
    /// Replaces finite-difference staggered gradient with:
    ///   `u -= (dt/rho) * IFFT( ddx_k_shift_pos * kappa * FFT(p) )`
    ///
    /// CPML gradient corrections are NOT applied in this path; spectral gradients
    /// are incompatible with CPML's finite-difference convolutional memory update.
    ///
    /// # Reference
    /// Treeby & Cox (2010), §II.A (k-space corrected FDTD velocity update).
    /// # Errors
    /// - Returns [`crate::KwaversError::InternalError`] if `kspace_ops` is unexpectedly `None`
    ///   despite the caller having confirmed its presence.
    ///
    fn update_velocity_kspace(&mut self, dt: f64) -> KwaversResult<()> {
        {
            let kops = self.kspace_ops.as_mut().ok_or_else(|| {
                KwaversError::InternalError("kspace_ops unexpectedly None".into())
            })?;
            kops.compute_grad_pos(&self.fields.p);
        }

        let shape = self.fields.p.shape();
        let (nx, ny, nz) = (shape[0], shape[1], shape[2]);

        {
            let kops = self.kspace_ops.as_ref().ok_or_else(|| {
                KwaversError::InternalError("kspace_ops unexpectedly None".into())
            })?;

            update_velocity_from_gradient(
                &mut self.fields.ux,
                &kops.grad_x,
                &self.materials.rho0,
                dt,
            );
            {
                let ux = self.fields.ux.view_mut();
                let mut boundary = ux
                    .slice_mut(&[(nx - 1, nx, 1), (0, ny, 1), (0, nz, 1)])
                    .expect("invariant: last-row ux boundary within FDTD grid");
                boundary.fill(0.0);
            }

            update_velocity_from_gradient(
                &mut self.fields.uy,
                &kops.grad_y,
                &self.materials.rho0,
                dt,
            );
            {
                let uy = self.fields.uy.view_mut();
                let mut boundary = uy
                    .slice_mut(&[(0, nx, 1), (ny - 1, ny, 1), (0, nz, 1)])
                    .expect("invariant: last-col uy boundary within FDTD grid");
                boundary.fill(0.0);
            }

            update_velocity_from_gradient(
                &mut self.fields.uz,
                &kops.grad_z,
                &self.materials.rho0,
                dt,
            );
            {
                let uz = self.fields.uz.view_mut();
                let mut boundary = uz
                    .slice_mut(&[(0, nx, 1), (0, ny, 1), (nz - 1, nz, 1)])
                    .expect("invariant: last-layer uz boundary within FDTD grid");
                boundary.fill(0.0);
            }
        }

        Ok(())
    }
}

impl FdtdSolver {
    /// Update velocity field using pressure gradient.
    ///
    /// Dispatch order:
    /// 1. **K-space** (`kspace_correction = Spectral`): spectral FFT gradient,
    ///    dispersion-free, CPML not applied.
    /// 2. **Staggered FD** (`staggered_grid = true`): Yee-cell forward-difference
    ///    gradient, CPML applied if present.
    /// 3. **Collocated FD** (`staggered_grid = false`): central-difference gradient,
    ///    CPML applied if present.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    #[inline]
    pub fn update_velocity(&mut self, dt: f64) -> KwaversResult<()> {
        if self.kspace_ops.is_some() {
            return self.update_velocity_kspace(dt);
        }
        if self.config.staggered_grid {
            return self.update_velocity_staggered(dt);
        }

        // Summation by parts, not the general central difference: the leapfrog
        // conserves energy only when the boundary term vanishes, and a
        // one-sided row breaks that (KW-SOL-081). SBP conserves in the weighted
        // norm the operator carries, which additionally admits a rigid wall
        // (KW-SOL-086) -- the plain skew-symmetric closure it replaced could
        // only give a pressure-release one.
        self.conservative_operator
            .apply_into(Axis::X, self.fields.p.view(), &mut self.dvx_scratch);
        self.conservative_operator
            .apply_into(Axis::Y, self.fields.p.view(), &mut self.dvy_scratch);
        self.conservative_operator.apply_into(
            Axis::Z,
            self.fields.p.view(),
            &mut self.divergence_scratch,
        );

        if let Some(ref mut cpml) = self.cpml_boundary {
            cpml.update_and_apply_p_gradient_correction(&mut self.dvx_scratch, 0);
            cpml.update_and_apply_p_gradient_correction(&mut self.dvy_scratch, 1);
            cpml.update_and_apply_p_gradient_correction(&mut self.divergence_scratch, 2);
        }

        update_velocity_from_gradient(
            &mut self.fields.ux,
            &self.dvx_scratch,
            &self.materials.rho0,
            dt,
        );
        update_velocity_from_gradient(
            &mut self.fields.uy,
            &self.dvy_scratch,
            &self.materials.rho0,
            dt,
        );
        update_velocity_from_gradient(
            &mut self.fields.uz,
            &self.divergence_scratch,
            &self.materials.rho0,
            dt,
        );

        apply_rigid_wall(
            &mut self.fields.ux,
            &mut self.fields.uy,
            &mut self.fields.uz,
        );

        Ok(())
    }

    /// Staggered-grid velocity update.
    ///
    /// ## Algorithm (Yee leapfrog, Virieux 1986)
    ///
    /// ```text
    /// u^{n+½}[i+½] = u^{n-½}[i+½] − (Δt / ρ_avg) · (p^n[i+1] − p^n`i`) / Δx
    /// ```
    ///
    /// Density is linearly averaged at the half-cell interface: `ρ_avg = (ρ`i` + ρ[i+1]) / 2`.
    /// The last row/column/layer of each velocity component is zeroed (Dirichlet at domain edge).
    ///
    /// ## Memory layout
    ///
    /// Phase 1 fills pre-allocated scratch buffers `dp_dx_scratch`, `dp_dy_scratch`,
    /// `dp_dz_scratch` using a vectorizable Zip slice-pair pattern — zero heap allocation
    /// per step. Phase 2 applies CPML corrections in-place. Phase 3 reads the scratch
    /// gradients and updates the velocity components.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn update_velocity_staggered(&mut self, dt: f64) -> KwaversResult<()> {
        if self.cpml_boundary.is_none() {
            return self.update_velocity_staggered_fused(dt);
        }
        if let Some(drp) = &self.drp_operator {
            drp.gradient_into(Axis::X, self.fields.p.view(), self.dvx_scratch.view_mut());
            drp.gradient_into(Axis::Y, self.fields.p.view(), self.dvy_scratch.view_mut());
            drp.gradient_into(
                Axis::Z,
                self.fields.p.view(),
                self.divergence_scratch.view_mut(),
            );
            if let Some(ref mut cpml) = self.cpml_boundary {
                cpml.update_and_apply_p_gradient_correction(&mut self.dvx_scratch, 0);
                cpml.update_and_apply_p_gradient_correction(&mut self.dvy_scratch, 1);
                cpml.update_and_apply_p_gradient_correction(&mut self.divergence_scratch, 2);
            }
            let [rho_x, rho_y, rho_z] = &self.staggered_density;
            update_velocity_from_gradient(&mut self.fields.ux, &self.dvx_scratch, rho_x, dt);
            update_velocity_from_gradient(&mut self.fields.uy, &self.dvy_scratch, rho_y, dt);
            update_velocity_from_gradient(&mut self.fields.uz, &self.divergence_scratch, rho_z, dt);
            return Ok(());
        }
        self.leapfrog_operator.gradient_into(
            Axis::X,
            self.fields.p.view(),
            &mut self.dvx_scratch.view_mut(),
        )?;
        self.leapfrog_operator.gradient_into(
            Axis::Y,
            self.fields.p.view(),
            &mut self.dvy_scratch.view_mut(),
        )?;
        self.leapfrog_operator.gradient_into(
            Axis::Z,
            self.fields.p.view(),
            &mut self.divergence_scratch.view_mut(),
        )?;

        if let Some(ref mut cpml) = self.cpml_boundary {
            cpml.update_and_apply_p_gradient_correction(&mut self.dvx_scratch, 0);
            cpml.update_and_apply_p_gradient_correction(&mut self.dvy_scratch, 1);
            cpml.update_and_apply_p_gradient_correction(&mut self.divergence_scratch, 2);
        }

        let [rho_x, rho_y, rho_z] = &self.staggered_density;
        update_velocity_from_gradient(&mut self.fields.ux, &self.dvx_scratch, rho_x, dt);
        update_velocity_from_gradient(&mut self.fields.uy, &self.dvy_scratch, rho_y, dt);
        update_velocity_from_gradient(&mut self.fields.uz, &self.divergence_scratch, rho_z, dt);
        Ok(())
    }

    /// The staggered velocity update with each gradient fused into its
    /// component's update: `v ← v − (Δt/ρ) G p` in one pass per component.
    ///
    /// Without a CPML nothing reads the gradient between its sweep and the
    /// update, so it need not reach a grid: leto sweeps it a plane at a time
    /// into a buffer that stays in cache, and the update reads it there. The
    /// arithmetic is [`update_velocity_from_gradient`]'s on the same swept
    /// values, so the velocities are unchanged to the bit. A CPML corrects
    /// the swept gradients in place first, and keeps the separate passes.
    fn update_velocity_staggered_fused(&mut self, dt: f64) -> KwaversResult<()> {
        let [rho_x, rho_y, rho_z] = &self.staggered_density;
        if let Some(drp) = &self.drp_operator {
            for (axis, velocity, density) in [
                (Axis::X, &mut self.fields.ux, rho_x),
                (Axis::Y, &mut self.fields.uy, rho_y),
                (Axis::Z, &mut self.fields.uz, rho_z),
            ] {
                drp.update_velocity_component(
                    axis,
                    self.fields.p.view(),
                    density.view(),
                    velocity.view_mut(),
                    dt,
                );
            }
            return Ok(());
        }
        for (axis, velocity, density) in [
            (Axis::X, &mut self.fields.ux, rho_x),
            (Axis::Y, &mut self.fields.uy, rho_y),
            (Axis::Z, &mut self.fields.uz, rho_z),
        ] {
            self.leapfrog_operator.map_gradient_into(
                axis,
                self.fields.p.view(),
                [density.view()],
                &mut velocity.view_mut(),
                |gradient, [rho], velocity| {
                    if rho > 1e-9 {
                        velocity - dt / rho * gradient
                    } else {
                        velocity
                    }
                },
            )?;
        }
        Ok(())
    }
}

/// Hold the wall-normal velocity at zero on every outer face.
///
/// This is the rigid wall, and on the collocated path it is what makes the
/// scheme conserve energy rather than merely approximately conserve it. The
/// summation-by-parts operator gives
///
/// ```text
///   d/dt ‖E‖_H = −( p_{N−1}u_{N−1} − p₀u₀ )
/// ```
///
/// per axis, so the energy is constant exactly when the wall-normal velocity
/// vanishes at the two end points. The condition is not decoration on top of a
/// conservative scheme — it is the half of it that lives at the boundary.
///
/// Only the normal component is held: a rigid wall is a slip wall, and the
/// tangential components carry no flux through it, so zeroing them would impose
/// a no-slip condition the inviscid equations do not have.
///
/// A PML, where configured, operates inside the domain and terminates against
/// this wall rather than replacing it.
fn apply_rigid_wall(ux: &mut Array3<f64>, uy: &mut Array3<f64>, uz: &mut Array3<f64>) {
    let [nx, ny, nz] = ux.shape();

    for j in 0..ny {
        for k in 0..nz {
            ux[[0, j, k]] = 0.0;
            ux[[nx - 1, j, k]] = 0.0;
        }
    }
    for i in 0..nx {
        for k in 0..nz {
            uy[[i, 0, k]] = 0.0;
            uy[[i, ny - 1, k]] = 0.0;
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            uz[[i, j, 0]] = 0.0;
            uz[[i, j, nz - 1]] = 0.0;
        }
    }
}

/// Half-cell densities on the three velocity faces: `½(ρ[i] + ρ[i+1])` along
/// each axis with the far face averaged with itself (`(i+1).min(n−1)`) — the
/// neighbour gather the staggered update performed per component per step,
/// now performed once so the update is a slice zip.
pub(crate) fn staggered_face_densities(density: &Array3<f64>) -> [Array3<f64>; 3] {
    let [nx, ny, nz] = density.shape();
    let face = |shift: [usize; 3]| {
        Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
            let neighbour = [
                (i + shift[0]).min(nx - 1),
                (j + shift[1]).min(ny - 1),
                (k + shift[2]).min(nz - 1),
            ];
            0.5 * (density[[i, j, k]] + density[neighbour])
        })
    };
    [face([1, 0, 0]), face([0, 1, 0]), face([0, 0, 1])]
}

#[cfg(test)]
mod tests {
    use super::update_velocity_from_gradient;

    /// One volume below the lane walker's parallel floor and one above it.
    const KERNEL_SHAPES: [[usize; 3]; 2] = [[5, 3, 7], [37, 29, 31]];

    fn kernel_field(shape: [usize; 3], seed: f64) -> leto::Array3<f64> {
        let values = (0..shape.iter().product::<usize>())
            .map(|index| (index as f64).mul_add(0.754_8, seed).sin())
            .collect();
        leto::Array3::from_shape_vec(shape, values).expect("values match the shape")
    }

    fn kernel_at(field: &leto::Array3<f64>, index: usize) -> f64 {
        field.as_slice().expect("owned arrays are contiguous")[index]
    }

    /// The lane kernel computes the per-element expression in the same order,
    /// including the density floor: every fourth density is zeroed so the skip
    /// branch runs on both paths.
    #[test]
    fn velocity_update_is_the_per_element_formula_to_the_bit() {
        const DT: f64 = 3.1e-8;
        for shape in KERNEL_SHAPES {
            let gradient = kernel_field(shape, 1.0);
            let mut density = kernel_field(shape, 2.0);
            for (index, rho) in density.iter_mut().enumerate() {
                *rho = if index % 4 == 0 { 0.0 } else { 1_000.0 + *rho };
            }
            let initial = kernel_field(shape, 3.0);
            let mut velocity = initial.clone();
            update_velocity_from_gradient(&mut velocity, &gradient, &density, DT);
            let same = (0..velocity.len()).all(|i| {
                let rho = kernel_at(&density, i);
                let expected = if rho > 1e-9 {
                    kernel_at(&initial, i) - DT / rho * kernel_at(&gradient, i)
                } else {
                    kernel_at(&initial, i)
                };
                kernel_at(&velocity, i).to_bits() == expected.to_bits()
            });
            assert!(same, "velocity update diverges at {shape:?}");
        }
    }
}
