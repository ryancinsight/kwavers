//! Barycentric pair moments of a touching pair on Sauter–Schwab angular
//! points, for the oscillatory kernels at any wavenumber k ≥ 0.
//!
//! On the angular point `(α, β, w)` of a sub-map, `y − x = ξ·d` with
//! `d = (y − Q₀) − (x − Q₀)` at `x̂ = α`, `ŷ = β`, ρ = |d|, and the
//! barycentric shape functions are `λ(ξp) = (1, 0, 0) + ξ q(p)`
//! (`sauter_schwab.rs`). After the radial integration in closed form each
//! kernel leaves a static factor times radial moments `m_j`, j = 0, 1, 2:
//! ```text
//!   S:  w J/ρ              · m_j = I_{j+2}(kρ)
//!   K:  w J (d·n_y)/ρ³     · m_j = ikρ I_{j+2} − I_{j+1}
//!   K': −w J (d·n_x)/ρ³    · m_j (as K)
//! ```
//! with `I_m(κ) = ∫₀¹ ξ^m e^{iκξ} dξ` ([`Wave`]), summed by one
//! accumulator, [`PairFrame::add`].

use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_math::fft::Complex64;

use super::geometry::{add, dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{radial_moments, PairPoint};

/// Moments indexed `[kernel][test node][trial node]` of `[S, K, K']`.
pub(crate) type Moments = [[[Complex64; 3]; 3]; 3];

/// Moments as they are summed over angular points: per kernel, with `s_j`
/// the kernel's static factor times its radial moment `m_j`,
/// `[Σ s₀, Σ s₁β₀, Σ s₁β₁, Σ s₁α₀, Σ s₁α₁, Σ s₂α₀β₀, Σ s₂α₀β₁, Σ s₂α₁β₀,
/// Σ s₂α₁β₁]`. The slopes of the barycentric coordinates are linear in
/// the directions, `q(p) = L p` with `L = [[−1, 0], [1, −1], [0, 1]]`, so
/// these nine sums give the nine moments of a kernel ([`Sums::moments`])
/// at a third fewer operations per point than the moments themselves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sums([[Complex64; 9]; 3]);

impl Sums {
    /// Zero sums.
    #[must_use]
    pub(crate) fn zero() -> Self {
        Self([[Complex64::ZERO; 9]; 3])
    }

    /// `self + other`.
    #[must_use]
    pub(crate) fn plus(&self, other: &Self) -> Self {
        let mut out = *self;
        for (o, v) in out.0.iter_mut().flatten().zip(other.0.iter().flatten()) {
            *o += *v;
        }
        out
    }

    /// The moments `M[kernel][a][b]` in the local vertex orders:
    /// `δ_{a0}δ_{b0} Σ s₀ + δ_{a0} (L Σ s₁β)_b + δ_{b0} (L Σ s₁α)_a +
    /// (L Σ s₂αβᵀ Lᵀ)_{ab}`.
    #[must_use]
    pub(crate) fn moments(&self) -> Moments {
        let lift = |v0: Complex64, v1: Complex64| [-v0, v0 - v1, v1];
        self.0.map(|[s0, b0, b1, a0, a1, d00, d01, d10, d11]| {
            let (beta, alpha) = (lift(b0, b1), lift(a0, a1));
            // L D, then (L D) Lᵀ row by row.
            let rows = [lift(d00, d10), lift(d01, d11)];
            let mut block = [[Complex64::ZERO; 3]; 3];
            for (a, row) in block.iter_mut().enumerate() {
                *row = lift(rows[0][a], rows[1][a]);
                row[0] += alpha[a];
            }
            for (entry, b) in block[0].iter_mut().zip(beta) {
                *entry += b;
            }
            block[0][0] += s0;
            block
        })
    }
}

impl std::iter::Sum for Sums {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |total, sums| total.plus(&sums))
    }
}

/// The oscillatory kernels at the wavenumber k.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wave {
    k: f64,
    /// 1/k; infinite at k = 0, where κ stays below the series limit of
    /// [`radial_moments`].
    inverse_k: f64,
}

impl Wave {
    pub(crate) fn new(k: f64) -> Self {
        Self {
            k,
            inverse_k: 1.0 / k,
        }
    }

    /// The wavenumber.
    pub(crate) fn k(self) -> f64 {
        self.k
    }
}

impl Wave {
    /// The radial moments `([m_0, m_1, m_2] of S, [m_0, m_1, m_2] of K
    /// and K')` at the chord length ρ (`inverse` = 1/ρ).
    #[inline]
    fn factors(self, rho: f64, inverse: f64) -> ([Complex64; 3], [Complex64; 3]) {
        let kappa = self.k * rho;
        let i = radial_moments(kappa, inverse * self.inverse_k);
        let ik = Complex64::new(0.0, kappa);
        ([i[1], i[2], i[3]], [0, 1, 2].map(|j| ik * i[j + 1] - i[j]))
    }
}

/// A flat triangle with its vertices reordered for a reference pair rule.
#[derive(Debug, Clone, Copy)]
struct Ordered {
    first: [f64; 3],
    second: [f64; 3],
}

impl Ordered {
    fn new(triangle: &FlatTriangle, order: [usize; 3]) -> Self {
        let q = order.map(|i| triangle.corners[i]);
        Self {
            first: sub(q[1], q[0]),
            second: sub(q[2], q[1]),
        }
    }

    /// `x − Q₀` at the reference point `p`.
    #[inline]
    fn offset(&self, p: [f64; 2]) -> [f64; 3] {
        add(scale(self.first, p[0]), scale(self.second, p[1]))
    }
}

/// A touching pair in the vertex orders of its reference pair rule.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PairFrame {
    x: Ordered,
    y: Ordered,
    /// `[n_x, n_y]`.
    normals: [[f64; 3]; 2],
    /// `4 A_x A_y / 4π`: the reference triangles' Jacobians and 1/4π.
    area: f64,
    /// One flat triangle twice: K and K' vanish and are not evaluated.
    flat_self: bool,
    orders: ([usize; 3], [usize; 3]),
    /// `D_x + D_y`, the largest chord.
    span: f64,
}

impl PairFrame {
    /// The pair `test`, `trial` with the local vertex orders `orders`
    /// (shared vertices first); `flat_self` for one triangle twice.
    pub(crate) fn new(
        test: &FlatTriangle,
        trial: &FlatTriangle,
        orders: ([usize; 3], [usize; 3]),
        flat_self: bool,
    ) -> Self {
        Self {
            x: Ordered::new(test, orders.0),
            y: Ordered::new(trial, orders.1),
            normals: [test.normal, trial.normal],
            area: 4.0 * test.area * trial.area / FOUR_PI,
            flat_self,
            orders,
            span: test.diameter + trial.diameter,
        }
    }

    /// `D_x + D_y`, the largest chord.
    #[must_use]
    pub(crate) fn span(&self) -> f64 {
        self.span
    }

    /// `d = (y − x)/ξ` at the reference directions `alpha`, `beta`.
    #[inline]
    pub(crate) fn chord(&self, alpha: [f64; 2], beta: [f64; 2]) -> [f64; 3] {
        sub(self.y.offset(beta), self.x.offset(alpha))
    }

    /// Add the angular point `(α, β, w)` to the sums `local` (in the
    /// local vertex orders).
    #[inline]
    pub(crate) fn add(&self, wave: Wave, local: &mut Sums, (alpha, beta, w): PairPoint) {
        let d = self.chord(alpha, beta);
        let rho = norm_sq(d).sqrt();
        // A point where the elements meet away from the shared entity (a
        // degenerate element) carries no integrand.
        if rho == 0.0 {
            return;
        }
        let inverse = 1.0 / rho;
        let (single, layer) = wave.factors(rho, inverse);
        let weight = w * self.area * inverse;
        let products = [
            beta[0],
            beta[1],
            alpha[0],
            alpha[1],
            alpha[0] * beta[0],
            alpha[0] * beta[1],
            alpha[1] * beta[0],
            alpha[1] * beta[1],
        ];
        add_sums(&mut local.0[0], single, weight, products);
        if !self.flat_self {
            let layer_weight = weight * inverse * inverse;
            let cy = layer_weight * dot(d, self.normals[1]);
            let cx = -layer_weight * dot(d, self.normals[0]);
            add_sums(&mut local.0[1], layer, cy, products);
            add_sums(&mut local.0[2], layer, cx, products);
        }
    }

    /// The sums (local vertex orders) over the angular points `rule`.
    #[must_use]
    pub(crate) fn moments(&self, wave: Wave, rule: &[PairPoint]) -> Sums {
        let mut local = Sums::zero();
        for &p in rule {
            self.add(wave, &mut local, p);
        }
        local
    }

    /// The moments of the sums `local` in the elements' own vertex orders.
    #[must_use]
    pub(crate) fn permute(&self, local: &Sums) -> Moments {
        let (x, y) = self.orders;
        let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
        for (block, part) in out.iter_mut().zip(&local.moments()) {
            for (a, row) in part.iter().enumerate() {
                for (b, &v) in row.iter().enumerate() {
                    block[x[a]][y[b]] = v;
                }
            }
        }
        out
    }

    /// The scale of each block of `moments` for [`gap`]: its largest entry,
    /// but at least 1e-9 of the single layer's over `D_x + D_y` (a fold of
    /// 1e-9 rad) for the double layers, which vanish on coplanar panels and
    /// there hold only rounding.
    #[must_use]
    pub(crate) fn block_scales(&self, moments: &Moments) -> [f64; 3] {
        let largest =
            moments.map(|block| block.iter().flatten().map(|v| v.norm()).fold(0.0, f64::max));
        let floor = 1e-9 * largest[0] / self.span;
        [largest[0], largest[1].max(floor), largest[2].max(floor)]
    }
}

/// The largest difference of an entry of `a` and `b`, each block against its
/// scale `scales` (the norm of the BEM tests' pair error); blocks of zero
/// scale are skipped.
#[must_use]
pub(crate) fn gap(a: &Moments, b: &Moments, scales: [f64; 3]) -> f64 {
    let mut worst = 0.0f64;
    for ((block, other), scale) in a.iter().zip(b).zip(scales) {
        if scale > 0.0 {
            for (u, v) in block.iter().flatten().zip(other.iter().flatten()) {
                worst = worst.max((*u - *v).norm() / scale);
            }
        }
    }
    worst
}

/// Add one point's terms to a kernel's sums: `m` its radial moments,
/// `c` its static factor and `products` `[β₀, β₁, α₀, α₁, α₀β₀, α₀β₁,
/// α₁β₀, α₁β₁]`.
#[inline]
fn add_sums(sums: &mut [Complex64; 9], m: [Complex64; 3], c: f64, products: [f64; 8]) {
    let (s0, s1, s2) = (m[0] * c, m[1] * c, m[2] * c);
    sums[0] += s0;
    for (sum, &p) in sums[1..5].iter_mut().zip(&products[..4]) {
        *sum += s1 * p;
    }
    for (sum, &p) in sums[5..].iter_mut().zip(&products[4..]) {
        *sum += s2 * p;
    }
}
