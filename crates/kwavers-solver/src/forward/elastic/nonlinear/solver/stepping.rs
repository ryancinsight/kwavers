use super::super::numerics::{flat, flat_mut};
use super::super::wave_field::NonlinearElasticWaveField;
use super::NonlinearElasticWaveSolver;
use crate::forward::lanes::LANE_PARALLEL_BYTES;
use core::cell::RefCell;
use hermes_simd::{vectorize, LaneKernel, Simd, SimdArch, SimdKernel};
use moirai_parallel::{for_each_unit_task_mut_with, WorkBytes};

/// The x-lines that one block advances side by side.
///
/// x is the slowest axis, so the samples of neighbouring lines at one x are
/// contiguous and a block works on rows of that many samples. 64 rows of 64
/// lines keep the three scratch fields of a block inside L2.
const BLOCK_LINES: usize = 64;

/// Reference displacement of the nonlinear speed, in metres.
const U_REF: f64 = 1e-3;

thread_local! {
    /// Scratch of the blocks a worker advances. The workers persist across
    /// calls, so it is allocated once per worker. Every block rewrites it
    /// before reading it.
    static BLOCK_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Minmod of three finite slopes: the smallest in magnitude when all share a
/// sign, else zero. All are positive exactly when the least is, so two
/// comparisons select, and a row of them vectorizes.
#[inline(always)]
fn minmod(a: f64, b: f64, c: f64) -> f64 {
    let lesser = |x: f64, y: f64| if y < x { y } else { x };
    let greater = |x: f64, y: f64| if y > x { y } else { x };
    let least = lesser(lesser(a, b), c);
    let greatest = greater(greater(a, b), c);
    if least > 0.0 {
        least
    } else if greatest < 0.0 {
        greatest
    } else {
        0.0
    }
}

/// Row `i` of a field of `width`-sample rows.
#[inline(always)]
fn row(rows: &[f64], width: usize, i: usize) -> &[f64] {
    &rows[i * width..][..width]
}

/// [`row`], for writing.
#[inline(always)]
fn row_mut(rows: &mut [f64], width: usize, i: usize) -> &mut [f64] {
    &mut rows[i * width..][..width]
}

/// The nonlinear transport of the fundamental along x, and its step.
#[derive(Clone, Copy)]
struct Transport {
    nx: usize,
    speed: f64,
    beta: f64,
    dt: f64,
    inv_dx: f64,
    viscosity: f64,
}

impl Transport {
    /// Periodic neighbour below. A remainder would cost an integer division.
    #[inline(always)]
    fn before(self, i: usize) -> usize {
        if i == 0 {
            self.nx - 1
        } else {
            i - 1
        }
    }

    /// Periodic neighbour above.
    #[inline(always)]
    fn after(self, i: usize) -> usize {
        if i + 1 == self.nx {
            0
        } else {
            i + 1
        }
    }

    /// `F(u) = c·u + ½·c·β·u²/u_ref`.
    #[inline(always)]
    fn flux(self, u: f64) -> f64 {
        self.speed
            .mul_add(u, 0.5 * self.speed * self.beta * (u * u) / U_REF)
    }

    /// `F'(u) = c·(1 + β·u/u_ref)`.
    #[inline(always)]
    fn wave_speed(self, u: f64) -> f64 {
        self.speed + self.speed * self.beta * u / U_REF
    }

    /// Upwind Godunov fluxes at `i + ½` from minmod-limited linear
    /// reconstruction, for the rows that `u` returns.
    #[inline(always)]
    fn interface_fluxes<'u>(
        self,
        width: usize,
        u: impl Fn(usize) -> &'u [f64],
        slopes: &mut [f64],
        fluxes: &mut [f64],
    ) {
        for i in 0..self.nx {
            let (left, here, right) = (u(self.before(i)), u(i), u(self.after(i)));
            let slope = row_mut(slopes, width, i);
            for k in 0..width {
                slope[k] = minmod(
                    0.5 * (right[k] - left[k]),
                    2.0 * (here[k] - left[k]),
                    2.0 * (right[k] - here[k]),
                );
            }
        }
        for i in 0..self.nx {
            let next = self.after(i);
            let (here, right) = (u(i), u(next));
            let (slope, slope_right) = (row(slopes, width, i), row(slopes, width, next));
            let flux = row_mut(fluxes, width, i);
            for k in 0..width {
                let below = 0.5f64.mul_add(slope[k], here[k]);
                let above = 0.5f64.mul_add(-slope_right[k], right[k]);
                let upwind = if self.wave_speed(0.5 * (below + above)) >= 0.0 {
                    below
                } else {
                    above
                };
                flux[k] = self.flux(upwind);
            }
        }
    }

    /// `u + Δt·L(u)` at one sample, from the fluxes on its two faces.
    #[inline(always)]
    fn advance(self, u: f64, flux: f64, flux_before: f64) -> f64 {
        let rate = -(flux - flux_before) * self.inv_dx;
        self.dt.mul_add(rate, u)
    }
}

/// One step of a block of neighbouring x-lines.
///
/// Sample `i` of line `l` is `previous[i·plane + first + l]`, and its new value
/// goes to `next[i][l]`.
struct BlockStep<'a, 'f> {
    transport: Transport,
    previous: &'a [f64],
    plane: usize,
    first: usize,
    next: &'a mut [&'f mut [f64]],
    scratch: &'a mut Vec<f64>,
}

impl LaneKernel<f64> for BlockStep<'_, '_> {
    type Output = ();

    /// Plain loops over rows. Inlining puts them in the instruction-set scope
    /// that [`vectorize`] opens, where they vectorize and the fused operations
    /// are instructions. Their results do not depend on that scope.
    #[inline(always)]
    fn call<A: SimdArch + SimdKernel<f64>>(self, _: Simd<f64, A>) {
        let Self {
            transport,
            previous,
            plane,
            first,
            next,
            scratch,
        } = self;
        let nx = transport.nx;
        let Some(width) = next.first().map(|values| values.len()) else {
            return;
        };
        let len = nx * width;
        if scratch.len() < 3 * len {
            scratch.resize(3 * len, 0.0);
        }
        let (stage, rest) = scratch.split_at_mut(len);
        let (slopes, rest) = rest.split_at_mut(len);
        let fluxes = &mut rest[..len];
        let u = |i: usize| &previous[i * plane + first..][..width];

        // Stage 1: u* = u + Δt·L(u).
        transport.interface_fluxes(width, u, slopes, fluxes);
        for i in 0..nx {
            let now = u(i);
            let flux = row(fluxes, width, i);
            let flux_before = row(fluxes, width, transport.before(i));
            let staged = row_mut(stage, width, i);
            for k in 0..width {
                staged[k] = transport.advance(now[k], flux[k], flux_before[k]);
            }
        }

        // Stage 2: ½(u + u* + Δt·L(u*)).
        let stage = &*stage;
        transport.interface_fluxes(width, |i| row(stage, width, i), slopes, fluxes);
        for (i, values) in next.iter_mut().enumerate() {
            let (now, staged) = (u(i), row(stage, width, i));
            let flux = row(fluxes, width, i);
            let flux_before = row(fluxes, width, transport.before(i));
            let values = &mut values[..width];
            for k in 0..width {
                values[k] = 0.5f64.mul_add(
                    now[k],
                    0.5 * transport.advance(staged[k], flux[k], flux_before[k]),
                );
            }
        }

        // Artificial dissipation, one x after the other in place.
        if transport.viscosity > 0.0 {
            let inv_dx2 = transport.inv_dx * transport.inv_dx;
            let (left, right) = (&mut slopes[..width], &mut fluxes[..width]);
            for i in 0..nx {
                left.copy_from_slice(&next[transport.before(i)][..width]);
                right.copy_from_slice(&next[transport.after(i)][..width]);
                let values = &mut next[i][..width];
                for k in 0..width {
                    let laplacian = (2.0f64.mul_add(-values[k], right[k]) + left[k]) * inv_dx2;
                    values[k] += transport.viscosity * transport.dt * laplacian;
                }
            }
        }
    }
}

impl NonlinearElasticWaveSolver {
    /// Update fundamental frequency displacement.
    ///
    /// ## Algorithm
    ///
    /// Solves the nonlinear Burgers-like equation per x-aligned line (j, k fixed):
    ///
    /// ```text
    /// ∂u/∂t + c(1 + β·u/u_ref) · ∂u/∂x = ν · ∂²u/∂x²
    /// ```
    ///
    /// using Heun's method (TVD-RK2) with a **minmod** flux limiter for shock
    /// capturing.  The scheme is TVD (total variation diminishing) and
    /// monotonicity-preserving.
    ///
    /// ## Theorem (Heun TVD-RK2)
    ///
    /// **Stage 1.** Compute interface fluxes F_{i+½} from piecewise-linear
    ///   reconstruction with minmod slopes; advance `u* = u⁰ + Δt·L(u⁰)`.
    ///
    /// **Stage 2.** Recompute fluxes from `u*`; combine:
    ///   `u¹ = ½(u⁰ + u* + Δt·L(u*))`.
    ///
    /// The minmod limiter ensures |TV(u¹)| ≤ |TV(u⁰)| (Harten 1983), preventing
    /// spurious oscillations near shocks.
    ///
    /// ## Parallelization
    ///
    /// The x-lines are independent. Blocks of [`BLOCK_LINES`] neighbouring lines
    /// advance together, each through its own rows of the new field, so no two
    /// tasks write one sample.
    ///
    /// ## Reference
    ///
    /// LeVeque RJ (2002). Finite Volume Methods for Hyperbolic Problems.
    /// Cambridge University Press. Ch. 6.
    pub(super) fn update_fundamental_frequency(
        &self,
        field: &mut NonlinearElasticWaveField,
        dt: f64,
    ) {
        let (nx, ny, nz) = self.grid.dimensions();
        let plane = ny * nz;
        let speed = self.shear_wave_speed;
        let transport = Transport {
            nx,
            speed,
            beta: self.config.nonlinearity_parameter,
            dt,
            inv_dx: 1.0 / self.grid.dx,
            viscosity: self.config.dissipation_coeff.max(0.0) * speed,
        };

        // Rotate the pre-step state into the history buffer without copying.
        // After the swap, `u_fundamental_prev` holds the state that the update
        // reads and `u_fundamental` holds stale data that it overwrites.
        core::mem::swap(&mut field.u_fundamental, &mut field.u_fundamental_prev);
        let previous = flat(&field.u_fundamental_prev);

        // The rows of the new field, block by block: nx rows each.
        let blocks = plane.div_ceil(BLOCK_LINES);
        let mut planes: Vec<_> = flat_mut(&mut field.u_fundamental)
            .chunks_exact_mut(plane)
            .map(|values| values.chunks_mut(BLOCK_LINES))
            .collect();
        let mut rows = Vec::with_capacity(blocks * nx);
        for _ in 0..blocks {
            rows.extend(planes.iter_mut().filter_map(Iterator::next));
        }

        // A block reads its old samples and writes its new ones.
        let block_bytes = 2 * nx * BLOCK_LINES * size_of::<f64>();
        for_each_unit_task_mut_with::<WorkBytes<LANE_PARALLEL_BYTES>, _, _, _, _>(
            &mut rows,
            nx,
            block_bytes,
            || (),
            |(), first_block, rows| {
                BLOCK_SCRATCH.with_borrow_mut(|scratch| {
                    for (block, next) in (first_block..).zip(rows.chunks_exact_mut(nx)) {
                        vectorize(BlockStep {
                            transport,
                            previous,
                            plane,
                            first: block * BLOCK_LINES,
                            next,
                            scratch: &mut *scratch,
                        });
                    }
                });
            },
        );
    }
}
