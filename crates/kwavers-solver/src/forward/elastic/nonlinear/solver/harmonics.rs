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
//! A step takes every order from `tₙ` to `tₙ₊₁`. The leapfrog difference
//! `(uⁿ⁺¹ − 2uⁿ + uⁿ⁻¹)/Δt²` is `∂²u/∂t²(tₙ) + O(Δt²)`, so the scheme is second
//! order only with its source at `tₙ` as well: `s(tₙ₊₁) = s(tₙ) + Δt ∂s/∂t + …`
//! would leave an error of first order. Each source therefore reads the lower
//! orders at `tₙ`. They have already advanced, which leaves that state in the
//! `_prev` buffers. Within an order, every stencil reads the same
//! immutable current field. Each cell replaces its own previous value
//! with the leapfrog result. Swapping the two buffers after the traversal
//! keeps adjacent cells independent without an extra allocation.
//!
//! ## Reference
//!
//! Chen, S., et al. (2013). "Harmonic motion detection in ultrasound
//! elastography." IEEE Trans. Med. Imaging, 32(5), 863–874.
//! DOI: 10.1109/TMI.2013.2239671

use super::super::numerics::{flat, InteriorStencil};
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;

/// Source of the second harmonic, `βu₁∇²u₁`, for a fundamental `u₁`.
fn second_harmonic_source(
    beta: f64,
    u1: &[f64],
) -> impl Fn(&InteriorStencil, usize) -> f64 + Send + Sync + '_ {
    move |stencil, at| beta * u1[at] * stencil.laplacian(u1, at)
}

impl NonlinearElasticWaveSolver {
    /// Set the harmonics at `t = −Δt`, which the first leapfrog step reads.
    ///
    /// They start at rest, `u(0) = ∂u/∂t(0) = 0`, so
    /// `u(−Δt) = ½Δt² s(0) + O(Δt³)`. Zero in its place is an initial velocity of
    /// `½Δt s(0)`, an error of first order. Only the source of `u₂` is nonzero
    /// at `t = 0`: the others contain a harmonic.
    pub(super) fn start_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        self.numerics.leapfrog(
            &field.u_second,
            &mut field.u_second_prev,
            dt,
            self.shear_wave_speed.powi(2),
            second_harmonic_source(
                0.5 * self.config.nonlinearity_parameter,
                flat(&field.u_fundamental),
            ),
        );
    }

    /// Advance every harmonic by one step (Chen 2013).
    ///
    /// The fundamental has already advanced; `u_fundamental_prev` holds it at the
    /// start of the step. See the module documentation for the equations.
    pub(super) fn generate_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        let beta = self.config.nonlinearity_parameter;
        let speed_sq = self.shear_wave_speed.powi(2);
        let u1 = flat(&field.u_fundamental_prev);

        // Second harmonic: βu₁∇²u₁.
        self.numerics.leapfrog(
            &field.u_second,
            &mut field.u_second_prev,
            dt,
            speed_sq,
            second_harmonic_source(beta, u1),
        );
        core::mem::swap(&mut field.u_second, &mut field.u_second_prev);

        // Third harmonic: β(u₁∇²u₂ + u₂∇²u₁ + 2∇u₁·∇u₂).
        if let (Some(u3), Some(u3_prev)) = (
            field.u_harmonics.first_mut(),
            field.u_harmonics_prev.first_mut(),
        ) {
            let u2 = flat(&field.u_second_prev);
            self.numerics
                .leapfrog(u3, u3_prev, dt, speed_sq, |stencil, at| {
                    beta * (u1[at] * stencil.laplacian(u2, at)
                        + u2[at] * stencil.laplacian(u1, at)
                        + 2.0 * stencil.gradient_dot(u1, u2, at))
                });
            core::mem::swap(u3, u3_prev);
        }

        // Order n = index + 3 ≥ 4: (βⁿ⁻²/n)·β(u₁∇²uₙ₋₁ + uₙ₋₁∇²u₁) [Chen 2013, Eq. 12],
        // where `u_harmonics_prev[index - 1]` holds uₙ₋₁ at `tₙ`.
        for index in 1..field.u_harmonics.len() {
            let order = index + 3;
            let factor = beta.powi(order as i32 - 1) / order as f64;
            let (lower, upper) = field.u_harmonics_prev.split_at_mut(index);
            let lower = flat(&lower[index - 1]);
            let (u_n, u_n_prev) = (&mut field.u_harmonics[index], &mut upper[0]);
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
