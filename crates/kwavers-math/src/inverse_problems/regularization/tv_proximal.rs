//! Gap-certified proximal operator of isotropic total variation on an
//! `N`-dimensional grid — the one TV prox shared by Plug-and-Play denoising,
//! photoacoustic TV-ISTA and regularized SIRT (kwavers#1869).
//!
//! # Problem
//!
//! ```text
//! prox_{w·TV}(f) = argmin_u ½‖u − f‖² + w·Σ_c |(D u)_c|₂
//! ```
//!
//! `D` takes unit-spaced forward differences `(D_α u)_c = u_{c+e_α} − u_c`
//! along every axis and none across the last plane of an axis (the discrete
//! Neumann boundary of Chambolle 2004, *J. Math. Imaging Vis.* 20, eq. 2.1).
//! A `frozen` mask removes every difference that touches a frozen voxel, so
//! frozen voxels are returned unchanged and do not smear into their
//! neighbours (TV on the graph of free voxels).
//!
//! # Algorithm
//!
//! The dual ROF problem `max_{|p_c| ≤ w} −½‖f − Dᵀp‖² + ½‖f‖²`, with primal
//! recovery `u = f − Dᵀp` (Chambolle 2004, eq. 9 and Thm. 3.1), is solved by
//! accelerated projected gradient — the fast gradient projection (FGP) of
//! Beck & Teboulle 2009, *IEEE Trans. Image Process.* 18(11):2419, Alg. 4 —
//! with step `1/(4d) ≤ 1/‖D‖²` for `d` axes longer than one cell (`‖D‖² < 4d`),
//! and the
//! gradient-based adaptive restart of O'Donoghue & Candès 2015, *Found.
//! Comput. Math.* 15:715, eq. 12.
//!
//! # Certificate
//!
//! For `u = f − Dᵀp` and `|p_c| ≤ w` the duality gap is
//! `G = Σ_c (w|(Du)_c| − ⟨p_c, (Du)_c⟩) ≥ 0`. The primal `P` is 1-strongly
//! convex, so `½‖u − u*‖² ≤ P(u) − P(u*) ≤ G` and `‖u − prox(f)‖ ≤ √(2G)`
//! (weak duality plus strong convexity; Beck 2017, *First-Order Methods in
//! Optimization*, SIAM, Thm. 5.25(b)). Every result reports that bound, and
//! the rounding of `u = f − Dᵀp`; it is certified when
//! `G ≤ relative_gap · objective`. The bound needs a feasible dual, so a
//! warm-start dual is first projected onto `{|p_c| ≤ w}` on the existing
//! edges (see [`TvProximal::apply`]).

use kwavers_core::error::{KwaversError, KwaversResult};

const DEFAULT_RELATIVE_GAP: f64 = 1e-10;
const DEFAULT_MAX_ITERATIONS: usize = 16_384;
const DEFAULT_VOXEL_ITERATION_BUDGET: usize = 64_000_000;
const MIN_BUDGETED_ITERATIONS: usize = 16;
const CERTIFICATE_INTERVAL: usize = 16;

/// Proximal operator of `w·TV` on a fixed row-major grid of rank `N`.
///
/// Build it once per grid (and frozen mask) and call [`Self::apply`] for each
/// input; the dual returned in `dual` warm-starts the next call.
#[derive(Debug, Clone)]
pub struct TvProximal<const N: usize> {
    strides: [usize; N],
    /// Bit `α` set: forward difference along `α` exists; bit `N + α`: backward.
    edges: Vec<u32>,
    /// Dual step `1/(4d)`, `d` the axes longer than one cell (0 if none).
    step: f64,
    max_iterations: usize,
    voxel_iteration_budget: Option<usize>,
    relative_gap: f64,
}

/// The convergence certificate of one [`TvProximal::apply`], without its
/// image: what a caller needs to judge or report an inexact prox.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TvCertificate {
    /// Primal objective `½‖u − f‖² + w·TV(u)` at the returned image.
    pub objective: f64,
    /// `w·TV(u)` at the returned image.
    pub weighted_variation: f64,
    /// Bound `√(2·gap)` on `‖u − prox_{w·TV}(f)‖₂` (see the module docs).
    pub error_bound: f64,
    /// Dual iterations taken.
    pub iterations: usize,
    /// Whether the duality gap met the relative target before the cap.
    pub certified: bool,
}

/// Result of one [`TvProximal::apply`].
#[derive(Debug, Clone, PartialEq)]
pub struct TvProximalSolution {
    /// The proximal point, row-major like the input.
    pub image: Vec<f64>,
    /// Primal objective `½‖u − f‖² + w·TV(u)` at `image`.
    pub objective: f64,
    /// `w·TV(image)`.
    pub weighted_variation: f64,
    /// Bound `√(2·gap)` on `‖image − prox_{w·TV}(f)‖₂` (see the module docs).
    pub error_bound: f64,
    /// Dual iterations taken.
    pub iterations: usize,
    /// Whether the duality gap met the relative target before the cap.
    pub certified: bool,
}

impl TvProximalSolution {
    /// The certificate of this solution, without the image.
    #[must_use]
    pub const fn certificate(&self) -> TvCertificate {
        TvCertificate {
            objective: self.objective,
            weighted_variation: self.weighted_variation,
            error_bound: self.error_bound,
            iterations: self.iterations,
            certified: self.certified,
        }
    }

    fn identity(input: &[f64]) -> Self {
        Self {
            image: input.to_vec(),
            objective: 0.0,
            weighted_variation: 0.0,
            error_bound: 0.0,
            iterations: 0,
            certified: true,
        }
    }
}

impl<const N: usize> TvProximal<N> {
    /// TV proximal operator on a row-major grid of `shape` (last axis
    /// fastest), with the default stopping rule: a relative duality gap of
    /// `1e-10`, at most 16 384 iterations, and at most `6.4e7` voxel-iterations
    /// (never fewer than 16 iterations). [`TvProximalSolution::certified`]
    /// reports when the cap, not the gap, ended the solve.
    ///
    /// At most 16 axes (each voxel's forward and backward edges are 32
    /// bits); a larger `N` fails to compile.
    ///
    /// # Errors
    /// Returns `Err` if the voxel count overflows `usize`.
    pub fn new(shape: [usize; N]) -> KwaversResult<Self> {
        const {
            assert!(N <= 16, "TV proximal operator supports at most 16 axes");
        }
        let voxels = shape
            .iter()
            .try_fold(1_usize, |count, &len| count.checked_mul(len))
            .ok_or_else(|| {
                KwaversError::InvalidInput(format!("TV grid {shape:?} overflows usize"))
            })?;
        let mut strides = [0; N];
        if voxels > 0 {
            let mut stride = 1;
            for axis in (0..N).rev() {
                strides[axis] = stride;
                stride *= shape[axis].max(1);
            }
        }
        let mut edges = Vec::with_capacity(voxels);
        let mut index = [0_usize; N];
        for _ in 0..voxels {
            let mut bits = 0_u32;
            for axis in 0..N {
                bits |= u32::from(index[axis] + 1 < shape[axis]) << axis;
                bits |= u32::from(index[axis] > 0) << (N + axis);
            }
            edges.push(bits);
            for axis in (0..N).rev() {
                index[axis] += 1;
                if index[axis] < shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
        let active = shape.iter().filter(|&&len| len > 1).count();
        Ok(Self {
            strides,
            edges,
            step: if active == 0 {
                0.0
            } else {
                0.25 / active as f64
            },
            max_iterations: DEFAULT_MAX_ITERATIONS,
            voxel_iteration_budget: Some(DEFAULT_VOXEL_ITERATION_BUDGET),
            relative_gap: DEFAULT_RELATIVE_GAP,
        })
    }

    /// Hold the voxels where `frozen` is `true` fixed: every difference that
    /// touches one is removed, so they are returned unchanged and do not
    /// couple to their neighbours. Masks accumulate over repeated calls.
    ///
    /// # Errors
    /// Returns `Err` if `frozen` does not have one entry per voxel.
    pub fn with_frozen(mut self, frozen: &[bool]) -> KwaversResult<Self> {
        if frozen.len() != self.edges.len() {
            return Err(KwaversError::InvalidInput(format!(
                "TV frozen mask has {} entries for {} voxels",
                frozen.len(),
                self.edges.len()
            )));
        }
        for (voxel, _) in frozen.iter().enumerate().filter(|(_, &f)| f) {
            for axis in 0..N {
                if self.edges[voxel] & (1 << axis) != 0 {
                    self.edges[voxel + self.strides[axis]] &= !(1 << (N + axis));
                }
                if self.edges[voxel] & (1 << (N + axis)) != 0 {
                    self.edges[voxel - self.strides[axis]] &= !(1 << axis);
                }
            }
            self.edges[voxel] = 0;
        }
        Ok(self)
    }

    /// Cap the dual iterations at `max_iterations` and drop the
    /// voxel-iteration budget, so the cap alone bounds the work.
    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self.voxel_iteration_budget = None;
        self
    }

    /// Stop once the duality gap is at most `relative_gap · objective`.
    ///
    /// # Errors
    /// Returns `Err` unless `relative_gap` is finite and nonnegative.
    pub fn with_relative_gap(mut self, relative_gap: f64) -> KwaversResult<Self> {
        if !relative_gap.is_finite() || relative_gap < 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "TV relative duality gap must be finite and nonnegative, got {relative_gap}"
            )));
        }
        self.relative_gap = relative_gap;
        Ok(self)
    }

    fn iteration_limit(&self) -> usize {
        self.voxel_iteration_budget
            .map_or(self.max_iterations, |budget| {
                self.max_iterations
                    .min((budget / self.edges.len().max(1)).max(MIN_BUDGETED_ITERATIONS))
            })
    }

    fn neighbour(&self, voxel: usize, axis: usize, forward: bool) -> Option<usize> {
        let bit = if forward { axis } else { N + axis };
        if self.edges[voxel] & (1 << bit) == 0 {
            None
        } else if forward {
            Some(voxel + self.strides[axis])
        } else {
            Some(voxel - self.strides[axis])
        }
    }

    fn differences(&self, u: &[f64], voxel: usize) -> [f64; N] {
        std::array::from_fn(|axis| {
            self.neighbour(voxel, axis, true)
                .map_or(0.0, |next| u[next] - u[voxel])
        })
    }

    /// `u = f + div p` (`div = −Dᵀ`); with `measure`, the rounding of that
    /// assignment, which the certificate must absorb.
    fn primal(&self, u: &mut [f64], f: &[f64], p: &[[f64; N]], measure: bool) -> f64 {
        let mut error = 0.0_f64;
        for (voxel, value) in u.iter_mut().enumerate() {
            let div = (0..N)
                .map(|axis| {
                    let own = if self.edges[voxel] & (1 << axis) == 0 {
                        0.0
                    } else {
                        p[voxel][axis]
                    };
                    own - self
                        .neighbour(voxel, axis, false)
                        .map_or(0.0, |previous| p[previous][axis])
                })
                .sum::<f64>();
            *value = f[voxel] + div;
            if measure {
                error = error.hypot((*value - f[voxel]) - div);
            }
        }
        error
    }

    /// Zero `p` on missing edges and where it is not finite, and project each
    /// `p_c` onto `{|p_c| ≤ weight}` (Chambolle 2004, eq. 9: the gap bound
    /// of the module docs needs a feasible dual). A component the FGP
    /// projection left within `4ε` relative of `weight` is kept as is, so a
    /// same-weight warm start is unchanged bit for bit; that excess lowers
    /// the computed gap by at most `4ε·w·TV(u) ≤ 4ε·objective`.
    fn make_feasible(&self, p: &mut [[f64; N]], weight: f64) {
        let radius = weight * 4.0f64.mul_add(f64::EPSILON, 1.0);
        for (component, &edges) in p.iter_mut().zip(&self.edges) {
            for (axis, value) in component.iter_mut().enumerate() {
                if edges & (1 << axis) == 0 {
                    *value = 0.0;
                }
            }
            let length = component.iter().fold(0.0_f64, |acc, &x| acc.hypot(x));
            if !length.is_finite() {
                *component = [0.0; N];
            } else if length > radius {
                let factor = weight / length;
                for value in component.iter_mut() {
                    *value *= factor;
                }
            }
        }
    }

    /// Proximal point of `weight·TV` at `input` (row-major, one value per
    /// voxel). `dual` warm-starts the solve and returns the dual of the best
    /// iterate; pass the same vector to successive calls on similar inputs.
    /// Any vector is accepted (another weight, another grid, non-finite
    /// entries): it is made dual feasible first, by zeroing components on
    /// edges this grid lacks or non-finite ones and projecting each `p_c`
    /// onto `{|p_c| ≤ weight}`, so the certificate stays valid.
    ///
    /// # Errors
    /// Returns `Err` if `input` has the wrong length or contains a non-finite
    /// value, `weight` is not finite and nonnegative, or the objective is not
    /// finite.
    pub fn apply(
        &self,
        input: &[f64],
        weight: f64,
        dual: &mut Vec<[f64; N]>,
    ) -> KwaversResult<TvProximalSolution> {
        let n = self.edges.len();
        if input.len() != n {
            return Err(KwaversError::InvalidInput(format!(
                "TV input has {} values for {n} voxels",
                input.len()
            )));
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "TV weight must be finite and nonnegative, got {weight}"
            )));
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err(KwaversError::InvalidInput("TV input must be finite".into()));
        }
        if weight == 0.0 || n <= 1 || self.step == 0.0 || input.iter().all(|&v| v == input[0]) {
            dual.clear();
            return Ok(TvProximalSolution::identity(input));
        }
        let norm = |v: [f64; N]| v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x));
        // Accumulate square roots of the gap terms in a norm so a tiny
        // objective cannot underflow before the distance bound is formed.
        let gap_term =
            |slack: f64, length: f64| core::f64::consts::SQRT_2 * slack.sqrt() * length.sqrt();
        let mut baseline = 0.0;
        let mut baseline_error = 0.0_f64;
        for voxel in 0..n {
            let length = norm(self.differences(input, voxel));
            baseline += weight * length;
            baseline_error = baseline_error.hypot(gap_term(weight, length));
        }
        if !baseline.is_finite() {
            return Err(KwaversError::InvalidInput(
                "TV proximal objective must be finite".into(),
            ));
        }
        // p = 0 is dual feasible and u = f primal feasible; its gap is w·TV(f).
        let mut best = TvProximalSolution {
            image: input.to_vec(),
            objective: baseline,
            weighted_variation: baseline,
            error_bound: baseline_error,
            iterations: 0,
            certified: false,
        };
        let certified = |s: &TvProximalSolution| {
            s.error_bound <= (2.0 * self.relative_gap).sqrt() * s.objective.sqrt()
        };
        let mut u = vec![0.0; n];
        let mut p = std::mem::take(dual);
        p.resize(n, [0.0; N]);
        self.make_feasible(&mut p, weight);
        let mut q = p.clone();
        let mut t = 1.0_f64;
        let limit = self.iteration_limit();
        for iteration in 0..=limit {
            if iteration % CERTIFICATE_INTERVAL == 0 || iteration == limit {
                let mut error_bound = self.primal(&mut u, input, &p, true);
                let (mut fidelity, mut weighted_variation) = (0.0, 0.0);
                for (voxel, p) in p.iter().enumerate() {
                    let d = self.differences(&u, voxel);
                    let length = norm(d);
                    let residual = u[voxel] - input[voxel];
                    fidelity += residual * (0.5 * residual);
                    weighted_variation += weight * length;
                    if length > 0.0 {
                        let support = (0..N).map(|a| p[a] * (d[a] / length)).sum::<f64>();
                        error_bound =
                            error_bound.hypot(gap_term((weight - support).max(0.0), length));
                    }
                }
                let objective = fidelity + weighted_variation;
                if objective.is_finite()
                    && error_bound.is_finite()
                    && (objective < best.objective
                        || (objective == best.objective && error_bound < best.error_bound))
                {
                    best.image.copy_from_slice(&u);
                    best.objective = objective;
                    best.weighted_variation = weighted_variation;
                    best.error_bound = error_bound;
                    dual.clone_from(&p);
                }
                best.iterations = iteration;
                if certified(&best) || iteration == limit {
                    break;
                }
            }
            self.primal(&mut u, input, &q, false);
            let next_t = (1.0 + (1.0 + 4.0 * t * t).sqrt()) * 0.5;
            let momentum = (t - 1.0) / next_t;
            let mut restart = 0.0;
            for voxel in 0..n {
                let d = self.differences(&u, voxel);
                let v: [f64; N] = std::array::from_fn(|a| {
                    if self.edges[voxel] & (1 << a) == 0 {
                        0.0
                    } else {
                        self.step.mul_add(d[a], q[voxel][a])
                    }
                });
                let length = norm(v);
                let factor = if length > weight {
                    weight / length
                } else {
                    1.0
                };
                for a in 0..N {
                    let next = factor * v[a];
                    let delta = next - p[voxel][a];
                    restart += (q[voxel][a] - next) * delta;
                    q[voxel][a] = next + momentum * delta;
                    p[voxel][a] = next;
                }
            }
            t = next_t;
            if restart > 0.0 {
                q.copy_from_slice(&p);
                t = 1.0;
            }
        }
        best.certified = certified(&best);
        Ok(best)
    }
}
