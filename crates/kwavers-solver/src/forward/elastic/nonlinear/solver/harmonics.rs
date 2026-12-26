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
//! ## Time levels and spatial updates
//!
//! Orders advance in ascending sequence, so each source reads the newly
//! updated lower orders. Within an order, every stencil reads the same
//! immutable current field. Each cell replaces its own previous value
//! with the leapfrog result. Swapping the two buffers after the traversal
//! keeps adjacent cells independent without an extra allocation.
//!
//! ## Reference
//!
//! Chen, S., et al. (2013). "Harmonic motion detection in ultrasound
//! elastography." IEEE Trans. Med. Imaging, 32(5), 863–874.
//! DOI: 10.1109/TMI.2013.2239671

use super::super::numerics::flat;
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;

impl NonlinearElasticWaveSolver {
    /// Advance every harmonic by one step (Chen 2013).
    ///
    /// Orders run in increasing `n`, so the source of `uₙ` reads the lower orders
    /// at the new time. See the module documentation for the equations.
    pub(super) fn generate_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        let beta = self.config.nonlinearity_parameter;
        let speed_sq = self.shear_wave_speed.powi(2);
        let u1 = flat(&field.u_fundamental);

        // Second harmonic: βu₁∇²u₁.
        self.numerics.leapfrog(
            &field.u_second,
            &mut field.u_second_prev,
            dt,
            speed_sq,
            |stencil, at| beta * u1[at] * stencil.laplacian(u1, at),
        );
        core::mem::swap(&mut field.u_second, &mut field.u_second_prev);

        // Third harmonic: β(u₁∇²u₂ + u₂∇²u₁ + 2∇u₁·∇u₂).
        if let (Some(u3), Some(u3_prev)) = (
            field.u_harmonics.first_mut(),
            field.u_harmonics_prev.first_mut(),
        ) {
            let u2 = flat(&field.u_second);
            self.numerics
                .leapfrog(u3, u3_prev, dt, speed_sq, |stencil, at| {
                    beta * (u1[at] * stencil.laplacian(u2, at)
                        + u2[at] * stencil.laplacian(u1, at)
                        + 2.0 * stencil.gradient_dot(u1, u2, at))
                });
            core::mem::swap(u3, u3_prev);
        }

        // Order n = index + 3 ≥ 4: (βⁿ⁻²/n)·β(u₁∇²uₙ₋₁ + uₙ₋₁∇²u₁) [Chen 2013, Eq. 12],
        // where `u_harmonics[index - 1]` holds uₙ₋₁.
        for index in 1..field.u_harmonics.len() {
            let order = index + 3;
            let factor = beta.powi(order as i32 - 1) / order as f64;
            let (lower, upper) = field.u_harmonics.split_at_mut(index);
            let lower = flat(&lower[index - 1]);
            let (u_n, u_n_prev) = (&mut upper[0], &mut field.u_harmonics_prev[index]);
            self.numerics
                .leapfrog(u_n, u_n_prev, dt, speed_sq, |stencil, at| {
                    factor
                        * (u1[at] * stencil.laplacian(lower, at)
                            + lower[at] * stencil.laplacian(u1, at))
                });
            core::mem::swap(u_n, u_n_prev);
        }
    }
}
