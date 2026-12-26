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
//! orders at `tₙ`. The fundamental has already advanced, so that state is in the
//! `_prev` buffer of the fundamental and the current buffers of the harmonics.
//! No source needs a value of the step in progress, so one traversal
//! advances every order and evaluates each Laplacian once. Each cell replaces
//! its own previous value with the leapfrog result; swapping the two buffers
//! afterwards keeps adjacent cells independent without an extra field.
//!
//! ## Reference
//!
//! Chen, S., et al. (2013). "Harmonic motion detection in ultrasound
//! elastography." IEEE Trans. Med. Imaging, 32(5), 863–874.
//! DOI: 10.1109/TMI.2013.2239671

use super::super::numerics::{flat, flat_mut, InteriorStencil};
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;
use crate::forward::lanes::for_each_x_plane;
use core::cell::RefCell;
use hermes_simd::{vectorize, LaneKernel, Simd, SimdArch, SimdKernel};
use leto::Array3;

thread_local! {
    /// Row scratch of the planes a worker advances, allocated once per worker.
    static ROW_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// `values ← 2u − values + Δt²(c²∇²u + s)` over one row.
#[inline(always)]
fn leapfrog_row(
    values: &mut [f64],
    now: &[f64],
    laplacian: &[f64],
    speed_sq: f64,
    dt_sq: f64,
    source: impl Fn(usize) -> f64,
) {
    let len = values.len();
    let (now, laplacian) = (&now[..len], &laplacian[..len]);
    for k in 0..len {
        let acceleration = speed_sq * laplacian[k] + source(k);
        values[k] = 2.0 * now[k] - values[k] + dt_sq * acceleration;
    }
}

/// One leapfrog step of every harmonic over the interior of one x-plane.
struct PlaneStep<'a, 'f> {
    stencil: InteriorStencil,
    speed_sq: f64,
    dt_sq: f64,
    beta: f64,
    /// `u₁, u₂, …` at `tₙ`, over the whole grid.
    now: &'a [&'a [f64]],
    /// `u₂, u₃, …` over this plane: `tₙ₋₁` on entry, `tₙ₊₁` on return.
    next: &'a mut [&'f mut [f64]],
    /// Flat index of the first sample of the plane.
    plane_start: usize,
    /// Samples along y and z.
    shape: [usize; 2],
    scratch: &'a mut Vec<f64>,
}

impl LaneKernel<f64> for PlaneStep<'_, '_> {
    type Output = ();

    /// Plain loops over rows, which vectorize in the instruction-set scope that
    /// [`vectorize`] opens. Their results do not depend on that scope.
    #[inline(always)]
    fn call<A: SimdArch + SimdKernel<f64>>(self, _: Simd<f64, A>) {
        let Self {
            stencil,
            speed_sq,
            dt_sq,
            beta,
            now,
            next,
            plane_start,
            shape: [ny, nz],
            scratch,
        } = self;
        let len = nz - 2;
        // One Laplacian per order, and ∇u₁·∇u₂.
        let rows = (now.len() + 1) * len;
        if scratch.len() < rows {
            scratch.resize(rows, 0.0);
        }
        let (laplacians, mixed) = scratch[..rows].split_at_mut(now.len() * len);
        for j in 1..ny - 1 {
            let within = j * nz + 1;
            let at = plane_start + within;
            for (index, u) in now.iter().enumerate() {
                stencil.laplacian(u, at, &mut laplacians[index * len..][..len]);
            }
            let u = |order: usize| &now[order - 1][at..][..len];
            let laplacian = |order: usize| &laplacians[(order - 1) * len..][..len];
            let (u1, laplacian_u1) = (u(1), laplacian(1));

            for (index, field) in next.iter_mut().enumerate() {
                let order = index + 2;
                let values = &mut field[within..][..len];
                let (un, laplacian_un) = (u(order), laplacian(order));
                // uₙ₋₁, whose product with u₁ drives uₙ.
                let (lower, laplacian_lower) = (u(order - 1), laplacian(order - 1));
                match order {
                    // βu₁∇²u₁
                    2 => leapfrog_row(values, un, laplacian_un, speed_sq, dt_sq, |k| {
                        beta * u1[k] * laplacian_u1[k]
                    }),
                    // β(u₁∇²u₂ + u₂∇²u₁ + 2∇u₁·∇u₂)
                    3 => {
                        stencil.gradient_dot(now[0], now[1], at, mixed);
                        let mixed = &mixed[..len];
                        leapfrog_row(values, un, laplacian_un, speed_sq, dt_sq, |k| {
                            beta * (u1[k] * laplacian_lower[k]
                                + lower[k] * laplacian_u1[k]
                                + 2.0 * mixed[k])
                        });
                    }
                    // (βⁿ⁻²/n)·β(u₁∇²uₙ₋₁ + uₙ₋₁∇²u₁) [Chen 2013, Eq. 12]
                    _ => {
                        let factor = beta.powi(order as i32 - 1) / order as f64;
                        leapfrog_row(values, un, laplacian_un, speed_sq, dt_sq, |k| {
                            factor * (u1[k] * laplacian_lower[k] + lower[k] * laplacian_u1[k])
                        });
                    }
                }
            }
        }
    }
}

impl NonlinearElasticWaveSolver {
    /// Set the harmonics at `t = −Δt`, which the first leapfrog step reads.
    ///
    /// They start at rest, `u(0) = ∂u/∂t(0) = 0`, so
    /// `u(−Δt) = ½Δt² s(0) + O(Δt³)`. Zero in its place is an initial velocity of
    /// `½Δt s(0)`, an error of first order. Only the source of `u₂` is nonzero
    /// at `t = 0`: the others contain a harmonic.
    pub(super) fn start_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        // From zero, a leapfrog step with half the source is ½Δt²s(0).
        self.leapfrog_harmonics(
            &[flat(&field.u_fundamental), flat(&field.u_second)],
            &mut [&mut field.u_second_prev],
            0.5 * self.config.nonlinearity_parameter,
            dt,
        );
    }

    /// Advance every harmonic by one step (Chen 2013).
    ///
    /// The fundamental has already advanced; `u_fundamental_prev` holds it at the
    /// start of the step. See the module documentation for the equations.
    pub(super) fn generate_harmonics(&self, field: &mut NonlinearElasticWaveField, dt: f64) {
        let mut now = vec![flat(&field.u_fundamental_prev), flat(&field.u_second)];
        now.extend(field.u_harmonics.iter().map(flat));
        let mut next = vec![&mut field.u_second_prev];
        next.extend(&mut field.u_harmonics_prev);
        self.leapfrog_harmonics(&now, &mut next, self.config.nonlinearity_parameter, dt);

        core::mem::swap(&mut field.u_second, &mut field.u_second_prev);
        for (u, u_prev) in field
            .u_harmonics
            .iter_mut()
            .zip(&mut field.u_harmonics_prev)
        {
            core::mem::swap(u, u_prev);
        }
    }

    /// `next ← 2u − next + Δt²(c²∇²u + s)` for the harmonics `u₂, u₃, …` in
    /// `now[1..]`, with the sources that `u₁ = now[0]` and `beta` give them.
    /// Cells on the faces keep their values.
    fn leapfrog_harmonics(
        &self,
        now: &[&[f64]],
        next: &mut [&mut Array3<f64>],
        beta: f64,
        dt: f64,
    ) {
        let (nx, ny, nz) = self.grid.dimensions();
        if nx < 3 || ny < 3 || nz < 3 {
            return;
        }
        let plane = ny * nz;
        // The new fields plane by plane: one row of `next.len()` planes per x.
        let mut fields: Vec<_> = next
            .iter_mut()
            .map(|field| flat_mut(field).chunks_exact_mut(plane))
            .collect();
        let orders = fields.len();
        let mut planes = Vec::with_capacity(nx * orders);
        for _ in 0..nx {
            planes.extend(fields.iter_mut().filter_map(Iterator::next));
        }

        // Per order, a plane is updated and its x-neighbours are read.
        let plane_bytes = 4 * plane * size_of::<f64>();
        for_each_x_plane(&mut planes, orders, plane_bytes, |i, next| {
            if i == 0 || i + 1 == nx {
                return;
            }
            ROW_SCRATCH.with_borrow_mut(|scratch| {
                vectorize(PlaneStep {
                    stencil: self.numerics.stencil(),
                    speed_sq: self.shear_wave_speed.powi(2),
                    dt_sq: dt * dt,
                    beta,
                    now,
                    next,
                    plane_start: i * plane,
                    shape: [ny, nz],
                    scratch,
                });
            });
        });
    }
}
