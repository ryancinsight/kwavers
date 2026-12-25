use super::super::coupler::MonolithicCoupler;
use super::super::spatial_operator::laplacian_3d_into;
use super::super::state_vector::field_block_view;
use crate::workspace::inplace_ops::scale_inplace;
use kwavers_core::error::KwaversResult;
use kwavers_field::UnifiedFieldType;
use leto::Array3;

impl MonolithicCoupler {
    /// Compute the implicit multiphysics residual `F(u)`.
    ///
    /// Evaluates the implicit residual for the coupled acoustic-optical-thermal
    /// system. Each physics field occupies a contiguous block of `nx` rows in
    /// the flattened `Array3<f64>` with total shape
    /// `(n_fields * nx, ny, nz)`.
    ///
    /// **Equations by field type:**
    ///
    /// | Field | Residual `F(u) = 0` |
    /// |-------|---------------------|
    /// | Pressure | `(p^{n+1} − 2p^n + p^{n-1}) − Δt²·c²·∇²p^{n+1} − Δt·Γ·μ_a·I = 0` (uses `p^{n-1} = p^n` on step 0) |
    /// | LightFluence | `(Φ − Φ^n) − Δt·c_light·(D·∇²Φ − μ_a·Φ) = 0` |
    /// | Temperature | `(T − T^n) − Δt·(κ·∇²T + μ_a·I/(ρ·c_p) + α_ac·p²/(ρ·c·ρ·c_p)) = 0` |
    /// | Other | `u − u^n = 0` |
    ///
    /// The assembly borrows field blocks from the stacked state and reuses one
    /// rate scratch buffer across rate-producing blocks. The flattened state
    /// remains the single source of truth during Newton residual evaluation.
    ///
    /// # Errors
    /// - Propagates validation errors from lower-level field/rate kernels.
    pub(in crate::multiphysics::monolithic) fn compute_residual(
        &self,
        u: &Array3<f64>,
        u_prev: &Array3<f64>,
        dt: f64,
        grid_dims: (usize, usize, usize),
        field_order: &[UnifiedFieldType],
    ) -> KwaversResult<Array3<f64>> {
        let (nx, ny, nz) = grid_dims;
        let (dx, dy, dz) = self.grid_spacing;

        let mut residual = u - u_prev;

        let idx_of =
            |ft: UnifiedFieldType| -> Option<usize> { field_order.iter().position(|&k| k == ft) };

        let pressure = idx_of(UnifiedFieldType::Pressure).map(|i| field_block_view(u, nx, i));
        let light = idx_of(UnifiedFieldType::LightFluence).map(|i| field_block_view(u, nx, i));

        let coeff = &self.physics_coefficients;
        let mut rate = Array3::zeros((nx, ny, nz));
        for (block, &ft) in field_order.iter().enumerate() {
            let row_start = block * nx;
            let field_block = field_block_view(u, nx, block);

            match ft {
                UnifiedFieldType::Pressure => {
                    // Dimensionally consistent pressure rate [Pa/s] from ∂²p/∂t² = c²∇²p
                    // over a single implicit step Δt: R = dt·c²·∇²p + Γ·μ_a·I.
                    let c2_dt = coeff.sound_speed * coeff.sound_speed * dt;
                    laplacian_3d_into(&field_block, grid_dims, dx, dy, dz, &mut rate);
                    scale_inplace(&mut rate, c2_dt);

                    if let Some(light_f) = light.as_ref() {
                        let gamma_mu_a = coeff.gruneisen * coeff.optical_absorption;
                        for (r_val, i_val) in rate.iter_mut().zip(light_f.iter()) {
                            {
                                *r_val += gamma_mu_a * i_val;
                            };
                        }
                    }
                }
                UnifiedFieldType::LightFluence => {
                    // Diffusion equation: ∂Φ/∂t = c_light · (D·∇²Φ − μ_a·Φ)
                    let c_light = aequitas::systems::si::constants::SPEED_OF_LIGHT.into_base();
                    let d = coeff.optical_diffusion()?;
                    laplacian_3d_into(&field_block, grid_dims, dx, dy, dz, &mut rate);
                    scale_inplace(&mut rate, c_light * d);
                    let c_mu_a = c_light * coeff.optical_absorption;
                    for (r_val, i_val) in rate.iter_mut().zip(field_block.iter()) {
                        {
                            *r_val -= c_mu_a * i_val;
                        };
                    }
                }
                UnifiedFieldType::Temperature => {
                    let kappa = coeff.thermal_diffusivity();
                    let inv_rho_cp = 1.0 / (coeff.density * coeff.specific_heat);
                    laplacian_3d_into(&field_block, grid_dims, dx, dy, dz, &mut rate);
                    scale_inplace(&mut rate, kappa);

                    if let Some(light_f) = light.as_ref() {
                        for (r_val, i_val) in rate.iter_mut().zip(light_f.iter()) {
                            {
                                *r_val += coeff.optical_absorption * i_val * inv_rho_cp;
                            };
                        }
                    }

                    if let Some(pres) = pressure.as_ref() {
                        let inv_rho_c = 1.0 / (coeff.density * coeff.sound_speed);
                        for (r_val, p_val) in rate.iter_mut().zip(pres.iter()) {
                            {
                                let intensity = p_val * p_val * inv_rho_c;
                                *r_val += coeff.acoustic_absorption * intensity * inv_rho_cp;
                            };
                        }
                    }
                }
                _ => continue,
            }

            let mut res_block = residual
                .slice_with_mut::<3>(&s![row_start..row_start + nx, .., ..])
                .expect("invariant: residual block slice within bounds");
            let res_slice = res_block
                .as_mut_slice()
                .expect("invariant: residual block is contiguous (leading-axis slice)");
            if ft == UnifiedFieldType::Pressure {
                if let Some(prev2) = self
                    .pressure_prev2
                    .as_ref()
                    .filter(|p| p.shape() == [nx, ny, nz])
                {
                    let p_prev = field_block_view(u_prev, nx, block);
                    for ((f_val, p_n), p_nm1) in
                        res_slice.iter_mut().zip(p_prev.iter()).zip(prev2.iter())
                    {
                        *f_val += p_nm1 - p_n;
                    }
                }
            }
            for (f_val, r_val) in res_slice.iter_mut().zip(rate.iter()) {
                *f_val -= dt * r_val;
            }
        }

        Ok(residual)
    }
}
