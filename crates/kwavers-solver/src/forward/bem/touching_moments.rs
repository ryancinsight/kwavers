//! Barycentric pair moments of a touching pair on Sauter–Schwab angular
//! points, for the oscillatory kernels and their static (k = 0) limit.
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
//! with `I_m(κ) = ∫₀¹ ξ^m e^{iκξ} dξ`. At k = 0, `I_m = 1/(m + 1)`, so the
//! static moments are real and need no exponential: [`Static`] gives them
//! at a third of the cost of [`Wave`]. Both go through one accumulator,
//! [`PairFrame::add`], monomorphised over the [`Radial`] factor.

use std::ops::{Add, AddAssign, Mul, Sub};

use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_math::fft::Complex64;

use super::geometry::{add, dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{radial_moments, PairPoint};

/// Moments indexed `[kernel][test node][trial node]` of `[S, K, K']`.
pub(crate) type Moments<T> = [[[T; 3]; 3]; 3];

/// A value the moments are summed in: `f64` (static) or `Complex64`.
pub(crate) trait Scalar:
    Copy + Add<Output = Self> + Sub<Output = Self> + AddAssign + Mul<f64, Output = Self>
{
    /// Zero.
    const ZERO: Self;
    /// Absolute value.
    fn magnitude(self) -> f64;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    #[inline]
    fn magnitude(self) -> f64 {
        self.abs()
    }
}

impl Scalar for Complex64 {
    const ZERO: Self = Complex64::ZERO;
    #[inline]
    fn magnitude(self) -> f64 {
        self.norm()
    }
}

/// Zero moments.
#[must_use]
pub(crate) fn zero<T: Scalar>() -> Moments<T> {
    [[[T::ZERO; 3]; 3]; 3]
}

/// Moments as they are summed over angular points: per kernel, with `s_j`
/// the kernel's static factor times its radial moment `m_j`,
/// `[Σ s₀, Σ s₁β₀, Σ s₁β₁, Σ s₁α₀, Σ s₁α₁, Σ s₂α₀β₀, Σ s₂α₀β₁, Σ s₂α₁β₀,
/// Σ s₂α₁β₁]`. The slopes of the barycentric coordinates are linear in
/// the directions, `q(p) = L p` with `L = [[−1, 0], [1, −1], [0, 1]]`, so
/// these nine sums give the nine moments of a kernel ([`Sums::moments`])
/// at a third fewer operations per point than the moments themselves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sums<T>([[T; 9]; 3]);

impl<T: Scalar> Sums<T> {
    /// Zero sums.
    #[must_use]
    pub(crate) fn zero() -> Self {
        Self([[T::ZERO; 9]; 3])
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
    pub(crate) fn moments(&self) -> Moments<T> {
        let lift = |v0: T, v1: T| [T::ZERO - v0, v0 - v1, v1];
        self.0.map(|[s0, b0, b1, a0, a1, d00, d01, d10, d11]| {
            let (beta, alpha) = (lift(b0, b1), lift(a0, a1));
            // L D, then (L D) Lᵀ row by row.
            let rows = [lift(d00, d10), lift(d01, d11)];
            let mut block = [[T::ZERO; 3]; 3];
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

impl<T: Scalar> std::iter::Sum for Sums<T> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |total, sums| total.plus(&sums))
    }
}

/// The radial moments `m_j` of the single and the double layer at the
/// chord length ρ (`inverse` = 1/ρ).
pub(crate) trait Radial: Copy {
    /// The value type of the moments.
    type Value: Scalar;
    /// `([m_0, m_1, m_2] of S, [m_0, m_1, m_2] of K and K')`.
    fn factors(self, rho: f64, inverse: f64) -> ([Self::Value; 3], [Self::Value; 3]);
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
    #[must_use]
    pub(crate) fn k(self) -> f64 {
        self.k
    }
}

impl Radial for Wave {
    type Value = Complex64;
    #[inline]
    fn factors(self, rho: f64, inverse: f64) -> ([Complex64; 3], [Complex64; 3]) {
        let kappa = self.k * rho;
        let i = radial_moments(kappa, inverse * self.inverse_k);
        let ik = Complex64::new(0.0, kappa);
        ([i[1], i[2], i[3]], [0, 1, 2].map(|j| ik * i[j + 1] - i[j]))
    }
}

/// The static kernels (k = 0), where `I_m = 1/(m + 1)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Static;

impl Radial for Static {
    type Value = f64;
    #[inline]
    fn factors(self, _: f64, _: f64) -> ([f64; 3], [f64; 3]) {
        const SINGLE: [f64; 3] = [1.0 / 3.0, 0.25, 0.2];
        const LAYER: [f64; 3] = [-0.5, -1.0 / 3.0, -0.25];
        (SINGLE, LAYER)
    }
}

/// The oscillatory kernels less their static limit, which stays bounded
/// where the static kernels are near-singular: as κ → 0 the factor of S
/// tends to ik/(j + 4) and that of K and K' to −k²(d·n)/(2(j + 4)ρ). A rule
/// that resolves the static moments on a box resolves these there too
/// (singularity subtraction).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Remainder(pub(crate) Wave);

impl Radial for Remainder {
    type Value = Complex64;
    #[inline]
    fn factors(self, rho: f64, inverse: f64) -> ([Complex64; 3], [Complex64; 3]) {
        let (single, layer) = self.0.factors(rho, inverse);
        let (rest, rest_layer) = Static.factors(rho, inverse);
        (
            [0, 1, 2].map(|j| single[j] - rest[j]),
            [0, 1, 2].map(|j| layer[j] - rest_layer[j]),
        )
    }
}

/// The oscillatory and the static moments in one pass, which share the
/// chord, its length and the shape products of every point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Both(pub(crate) Wave);

/// A value of [`Both`]: oscillatory and static.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pair {
    pub(crate) wave: Complex64,
    pub(crate) rest: f64,
}

impl Add for Pair {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            wave: self.wave + o.wave,
            rest: self.rest + o.rest,
        }
    }
}

impl Sub for Pair {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            wave: self.wave - o.wave,
            rest: self.rest - o.rest,
        }
    }
}

impl AddAssign for Pair {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.wave += o.wave;
        self.rest += o.rest;
    }
}

impl Mul<f64> for Pair {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self {
            wave: self.wave * s,
            rest: self.rest * s,
        }
    }
}

impl Scalar for Pair {
    const ZERO: Self = Self {
        wave: Complex64::ZERO,
        rest: 0.0,
    };
    /// The oscillatory value's.
    #[inline]
    fn magnitude(self) -> f64 {
        self.wave.norm()
    }
}

impl Radial for Both {
    type Value = Pair;
    #[inline]
    fn factors(self, rho: f64, inverse: f64) -> ([Pair; 3], [Pair; 3]) {
        let (wave, layer) = self.0.factors(rho, inverse);
        let (rest, rest_layer) = Static.factors(rho, inverse);
        let join = |w: [Complex64; 3], r: [f64; 3]| {
            [0, 1, 2].map(|j| Pair {
                wave: w[j],
                rest: r[j],
            })
        };
        (join(wave, rest), join(layer, rest_layer))
    }
}

impl Sums<f64> {
    /// The static sums as oscillatory ones.
    #[must_use]
    pub(crate) fn complex(&self) -> Sums<Complex64> {
        Sums(self.0.map(|k| k.map(|v| Complex64::new(v, 0.0))))
    }
}

impl Sums<Pair> {
    /// The oscillatory and the static sums.
    #[must_use]
    pub(crate) fn split(&self) -> (Sums<Complex64>, Sums<f64>) {
        (
            Sums(self.0.map(|k| k.map(|v| v.wave))),
            Sums(self.0.map(|k| k.map(|v| v.rest))),
        )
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
    pub(crate) fn add<R: Radial>(
        &self,
        radial: R,
        local: &mut Sums<R::Value>,
        (alpha, beta, w): PairPoint,
    ) {
        let d = self.chord(alpha, beta);
        let rho = norm_sq(d).sqrt();
        // A point where the elements meet away from the shared entity (a
        // degenerate element) carries no integrand.
        if rho == 0.0 {
            return;
        }
        let inverse = 1.0 / rho;
        let (single, layer) = radial.factors(rho, inverse);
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
    pub(crate) fn moments<R: Radial>(&self, radial: R, rule: &[PairPoint]) -> Sums<R::Value> {
        let mut local = Sums::zero();
        for &p in rule {
            self.add(radial, &mut local, p);
        }
        local
    }

    /// The moments of the sums `local` in the elements' own vertex orders.
    #[must_use]
    pub(crate) fn permute<T: Scalar>(&self, local: &Sums<T>) -> Moments<T> {
        let (x, y) = self.orders;
        let mut out = zero();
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
    pub(crate) fn block_scales<T: Scalar>(&self, moments: &Moments<T>) -> [f64; 3] {
        let largest = moments.map(|block| {
            block
                .iter()
                .flatten()
                .map(|v| v.magnitude())
                .fold(0.0, f64::max)
        });
        let floor = 1e-9 * largest[0] / self.span;
        [largest[0], largest[1].max(floor), largest[2].max(floor)]
    }
}

/// The largest difference of an entry of `a` and `b`, each block against its
/// scale `scales` (the norm of the BEM tests' pair error); blocks of zero
/// scale are skipped.
#[must_use]
pub(crate) fn gap<T: Scalar>(a: &Moments<T>, b: &Moments<T>, scales: [f64; 3]) -> f64 {
    let mut worst = 0.0f64;
    for ((block, other), scale) in a.iter().zip(b).zip(scales) {
        if scale > 0.0 {
            for (u, v) in block.iter().flatten().zip(other.iter().flatten()) {
                worst = worst.max((*u - *v).magnitude() / scale);
            }
        }
    }
    worst
}

/// Add one point's terms to a kernel's sums: `m` its radial moments,
/// `c` its static factor and `products` `[β₀, β₁, α₀, α₁, α₀β₀, α₀β₁,
/// α₁β₀, α₁β₁]`.
#[inline]
fn add_sums<T: Scalar>(sums: &mut [T; 9], m: [T; 3], c: f64, products: [f64; 8]) {
    let (s0, s1, s2) = (m[0] * c, m[1] * c, m[2] * c);
    sums[0] += s0;
    for (sum, &p) in sums[1..5].iter_mut().zip(&products[..4]) {
        *sum += s1 * p;
    }
    for (sum, &p) in sums[5..].iter_mut().zip(&products[4..]) {
        *sum += s2 * p;
    }
}
