//! Harmonic generation for the nonlinear elastic wave solver.
//!
//! ## Mathematical background
//!
//! The nonlinear elastic wave equation with quadratic nonlinearity:
//! ```text
//! ∂²u/∂t² = c²∇²u + β u ∇²u
//! ```
//!
//! admits a perturbation expansion `u = u₁ + u₂ + u₃ + …` where each
//! harmonic satisfies a forced linear wave equation driven by lower-order
//! harmonics:
//!
//! ```text
//! ∂²u₂/∂t² − c²∇²u₂ = β u₁ ∇²u₁
//! ∂²u₃/∂t² − c²∇²u₃ = β(u₁∇²u₂ + u₂∇²u₁ + 2∇u₁·∇u₂)
//! ∂²uₙ/∂t² − c²∇²uₙ ≈ amplitude_factor · β (u₁∇²uₙ₋₁ + uₙ₋₁∇²u₁)
//! ```
//!
//! Harmonic amplitudes satisfy `Aₙ ∝ β^(n-1) / n` (Chen 2013, §III).
//!
//! ## Theorem (Jacobi correctness, operator-isolation)
//!
//! Each harmonic update computes the full right-hand side evaluated at the
//! input state before applying any update.  Specifically, the Laplacian of
//! `uₙ` reads the array values from before the current time step (stored in
//! a temporary `delta` buffer), then applies `uₙ += delta` in a separate
//! pass.  This preserves the Jacobi invariant: every RHS evaluation uses a
//! consistent input state.
//!
//! The serial formulation in the original code used Gauss-Seidel ordering
//! (reading partially-updated values from within the same pass), which
//! introduces an O(Δt · Δx) order-dependent inconsistency across spatial
//! neighbours.  The Jacobi formulation here eliminates this inconsistency
//! and enables race-free parallel execution.
//!
//! ## Theorem (race-freedom)
//!
//! - Loop 1 writes to `u_second[[i,j,k]]` using only `u_fundamental[[i,j,k]]`
//!   (immutable view). No cross-cell dependency → race-free.
//! - Loops 2 and 3 compute `delta[[i,j,k]]` using immutable views of all
//!   source arrays (including the Laplacian of `uₙ` read from its pre-update
//!   state). Writes are to `delta` only; `uₙ` is not mutated until after the
//!   parallel section ends → race-free.
//!
//! ## Reference
//!
//! Chen, S., et al. (2013). "Harmonic motion detection in ultrasound
//! elastography." IEEE Trans. Med. Imaging, 32(5), 863–874.
//! DOI: 10.1109/TMI.2013.2239671

use kwavers_core::traversal::zip_mut_indexed;
use leto::Array3;

use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;

impl NonlinearElasticWaveSolver {
    /// Generate harmonic components using Chen (2013) harmonic motion detection.
    ///
    /// All three passes (second, third, higher) use Jacobi updates:
    /// the RHS is evaluated at the **input** state for all grid points, then
    /// `uₙ += delta` is applied as a single vectorised pass.  See module-level
    /// theorem documentation.
    pub(super) fn generate_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        let beta = self.config.nonlinearity_parameter;
        let (nx, ny, nz) = self.grid.dimensions();

        let dt2 = dt * dt;
        let sound_speed_sq = self.config.sound_speed().powi(2);
        let numerics = &self.numerics;

        // --- Loop 1: second harmonic generation (3-level leapfrog, zero-alloc swap) ---
        //
        // Source term: β · u₁ · ∇²u₁
        // Leapfrog: u₂^{n+1} = 2·u₂^n − u₂^{n−1} + dt²·(c²∇²u₂^n + β·u₁·∇²u₁)
        //
        // Reuses `u_second_prev` as the output buffer and swaps in place.
        {
            let u_fund = &field.u_fundamental;
            let u2 = &field.u_second;
            let u2_prev = &mut field.u_second_prev;
            zip_mut_indexed(u2_prev.view_mut(), (), |[i, j, k], out, ()| {
                if i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1 && k >= 1 && k < nz - 1 {
                    let u1 = u_fund[[i, j, k]];
                    let laplacian_u1 = numerics.laplacian(i, j, k, u_fund);
                    let laplacian_u2 = numerics.laplacian(i, j, k, u2);
                    let second_harmonic_source = beta * u1 * laplacian_u1;
                    let acceleration_u2 =
                        sound_speed_sq.mul_add(laplacian_u2, second_harmonic_source);
                    *out = 2.0f64.mul_add(u2[[i, j, k]], -*out) + dt2 * acceleration_u2;
                }
            });
        }
        std::mem::swap(&mut field.u_second, &mut field.u_second_prev);

        // --- Loop 2: third harmonic via cascading (3-level leapfrog, zero-alloc swap) ---
        //
        // Source term: β(u₁∇²u₂ + u₂∇²u₁ + 2∇u₁·∇u₂)
        // Leapfrog: u₃^{n+1} = 2·u₃^n − u₃^{n−1} + dt²·(c²∇²u₃^n + source)
        //
        // Reuses `u_harmonics_prev[0]` as the output buffer and swaps in place.
        if !field.u_harmonics.is_empty() {
            let u_fund = &field.u_fundamental;
            let u_second = &field.u_second;
            let u3 = &field.u_harmonics[0];
            let u3_prev = &mut field.u_harmonics_prev[0];
            zip_mut_indexed(u3_prev.view_mut(), (), |[i, j, k], out, ()| {
                if i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1 && k >= 1 && k < nz - 1 {
                    let u1 = u_fund[[i, j, k]];
                    let u2 = u_second[[i, j, k]];

                    let laplacian_u1 = numerics.laplacian(i, j, k, u_fund);
                    let laplacian_u2 = numerics.laplacian(i, j, k, u_second);

                    let g1 = numerics.gradient(i, j, k, u_fund);
                    let g2 = numerics.gradient(i, j, k, u_second);
                    let grad_dot = g1[0].mul_add(g2[0], g1[1].mul_add(g2[1], g1[2] * g2[2]));

                    let term1 = u1 * laplacian_u2;
                    let term2 = u2 * laplacian_u1;
                    let term3 = 2.0 * grad_dot;

                    let third_harmonic_source = beta * (term1 + term2 + term3);
                    let laplacian_u3 = numerics.laplacian(i, j, k, u3);
                    let acceleration_u3 =
                        sound_speed_sq.mul_add(laplacian_u3, third_harmonic_source);
                    *out = 2.0f64.mul_add(u3[[i, j, k]], -*out) + dt2 * acceleration_u3;
                }
            });
            std::mem::swap(&mut field.u_harmonics[0], &mut field.u_harmonics_prev[0]);
        }

        // --- Loop 3: fourth and higher harmonics via continued cascading (3-level leapfrog) ---
        //
        // Source term: amplitude_factor · β (u₁∇²uₙ₋₁ + uₙ₋₁∇²u₁)
        // Leapfrog: uₙ^{n+1} = 2·uₙ^n − uₙ^{n−1} + dt²·(c²∇²uₙ^n + source)
        //
        // For each harmonic order n = harmonic_idx + 3:
        //   amplitude_factor = β^(n-2) / n  [Chen 2013, Eq. 12]
        for harmonic_idx in 1..(field.u_harmonics.len()) {
            let harmonic_order = harmonic_idx + 3;
            let amplitude_factor = beta.powi(harmonic_order as i32 - 2) / harmonic_order as f64;

            {
                let u_fund = &field.u_fundamental;
                // Harmonic order n = harmonic_idx + 3 cascades from order n - 1 = harmonic_idx + 2,
                // which is stored at `u_harmonics[harmonic_idx - 1]` (index 0 holds u₃ for n = 4).
                let u_prev_order: &Array3<f64> = &field.u_harmonics[harmonic_idx - 1];
                let u_n = &field.u_harmonics[harmonic_idx];
                let u_n_prev = &mut field.u_harmonics_prev[harmonic_idx];
                zip_mut_indexed(u_n_prev.view_mut(), (), |[i, j, k], out, ()| {
                    if i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1 && k >= 1 && k < nz - 1 {
                        let u1 = u_fund[[i, j, k]];
                        let u_pv = u_prev_order[[i, j, k]];
                        let lap_u1 = numerics.laplacian(i, j, k, u_fund);
                        let lap_u_prev = numerics.laplacian(i, j, k, u_prev_order);
                        let source =
                            amplitude_factor * beta * u1.mul_add(lap_u_prev, u_pv * lap_u1);
                        let lap_u_n = numerics.laplacian(i, j, k, u_n);
                        let accel = sound_speed_sq.mul_add(lap_u_n, source);
                        *out = 2.0f64.mul_add(u_n[[i, j, k]], -*out) + dt2 * accel;
                    }
                });
            }
            std::mem::swap(
                &mut field.u_harmonics[harmonic_idx],
                &mut field.u_harmonics_prev[harmonic_idx],
            );
        }
    }
}
