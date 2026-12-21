//! Sauter–Schwab quadrature for singular Galerkin element pairs.
//!
//! A Galerkin boundary-element entry is a double integral
//! `∫_{τ_x} ∫_{τ_y} k(x, y) dA_y dA_x` over a test and a trial triangle. When
//! the two triangles touch, the kernel is singular on their intersection.
//! Sauter & Schwab split the four-dimensional domain into simplices on which
//! a Duffy-type change of variables
//! `(ξ, η₁, η₂, η₃) ∈ [0, 1]⁴ → (x̂, ŷ)` makes `ŷ − x̂` proportional to ξ and
//! supplies a Jacobian that cancels the singularity.
//!
//! Both triangles are parametrised over the reference triangle
//! `τ̂ = {0 ≤ x̂₂ ≤ x̂₁ ≤ 1}`, `x = Q₀ + x̂₁ (Q₁ − Q₀) + x̂₂ (Q₂ − Q₁)`, with
//! the vertices ordered so that the shared vertex is `Q₀` (vertex-adjacent)
//! or the shared edge is `Q₀Q₁` in both triangles (edge-adjacent).
//!
//! | relation | sub-maps | Jacobian |
//! |---|---|---|
//! | coincident | 6 | ξ³η₁²η₂ |
//! | common edge | 5 | ξ³η₁² (first), ξ³η₁²η₂ (others) |
//! | common vertex | 2 | ξ³η₂ |
//!
//! # The radial direction in closed form
//!
//! Every sub-map is homogeneous in ξ: `x̂ = ξ·α(η)`, `ŷ = ξ·β(η)` and the
//! Jacobian is `ξ³ J(η)`, so with the shared vertex at `Q₀` of both
//! triangles `y − x = ξ·d(η)` and `R = ξρ`, `ρ = |d|`. The barycentric
//! shape functions are affine in ξ, `λ_a(ξα) = δ_{a0} + ξ q_a(α)`, and the
//! kernels times the Jacobian leave, with κ = kρ,
//! ```text
//!   S:  J/(4πρ)              · ξ² e^{iκξ}
//!   K:  J (d·n_y)/(4πρ³)     · ξ (iκξ − 1) e^{iκξ}
//!   K': −J (d·n_x)/(4πρ³)    · ξ (iκξ − 1) e^{iκξ}
//! ```
//! times a quadratic in ξ from the shape functions. The radial integrals are
//! therefore the moments `I_m(κ) = ∫₀¹ ξ^m e^{iκξ} dξ`, 1 ≤ m ≤ 4, which
//! [`radial_moments`] evaluates exactly (Gradshteyn & Ryzhik 2007, 2.321.2),
//! and only the three angular directions η are integrated numerically.
//! Radial quadrature, whose order had to follow the phase and the degree of
//! the polynomial factor (orders 3–5 erred by up to 6.4e-4 just below their
//! limits, kwavers #1921), has no error left; the angular rule costs n³
//! points per sub-map instead of n_ξ·n³.
//!
//! # Angular order
//!
//! The angular integrand is the static factor above (complex poles about ½
//! from the cube) times `I_m(kρ(η))`, which oscillates like e^{ikρ} with ρ
//! up to D_x + D_y. [`ANGULAR_LADDER`] gives each order the largest phase
//! k·(D_x + D_y) at which it meets [`PHASE_TOLERANCE`], calibrated against
//! order 32 on shape-regular pairs (see its docs); [`SauterSchwabLadder`]
//! gives each touching pair the lowest order whose limit covers its phase.
//! Past the last limit the order stays at [`MAX_ORDER`] and assembly logs a
//! warning. Pairs of irregular shape are probed, escalated to higher
//! orders or graded by `sauter_schwab_graded.rs`.
//!
//! # References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.2 (identical panels, common edge, common vertex).
//! - Erichsen, S. & Sauter, S.A. (1998). Efficient automatic quadrature in
//!   3-d Galerkin BEM. *Comput. Methods Appl. Mech. Eng.* 157:215–224.
//! - Gradshteyn, I.S. & Ryzhik, I.M. (2007). *Table of Integrals, Series,
//!   and Products*, 7th ed., 2.321.2.

use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;

use super::singular::UnitGaussLegendre;
#[cfg(doc)]
use super::triangle_rules::PHASE_TOLERANCE;

/// `(angular order, largest phase k·(D_x + D_y))`: 0.95 of the largest
/// phase up to which the order meets [`PHASE_TOLERANCE`] on every
/// shape-regular test pair, scanned in steps of 0.05 against order 32
/// (orders 28 and 32 agree to 1e-13) over 73 pairs: the fixtures of
/// `tests_touching_pairs.rs`, every touching pair of three level-3 icosphere
/// faces, and 30 random coincident, edge (folded by up to 90°) and vertex
/// pairs of aspect ≤ 1.75 (kwavers #1921). The measured limits are 13.7,
/// 17.2, 20.7, 24.55, 28.65, 32.55, 36.45, 40.6, 44.8 and 48.85; the
/// limiting pair is the flat equilateral edge pair from order 8 on. Order 6
/// errs by 1.0e-5 on a random vertex pair (aspects 1.50 and 1.64) at k = 0
/// and order 7 by at most 8.9e-7 there, so the ladder starts at 7.
pub(crate) const ANGULAR_LADDER: [(usize, f64); 10] = [
    (7, 13.0),
    (8, 16.3),
    (9, 19.6),
    (10, 23.3),
    (11, 27.2),
    (12, 30.9),
    (13, 34.6),
    (14, 38.5),
    (15, 42.5),
    (16, 46.4),
];
/// Highest angular order.
pub(crate) const MAX_ORDER: usize = ANGULAR_LADDER[ANGULAR_LADDER.len() - 1].0;

/// The position in [`ANGULAR_LADDER`] of the lowest order that covers
/// `phase`, or `None` past the last limit (or for NaN).
fn rung(phase: f64) -> Option<usize> {
    ANGULAR_LADDER.iter().position(|&(_, limit)| phase <= limit)
}

/// The angular order for a touching pair with the phase spread `phase` =
/// k·(D_x + D_y); [`MAX_ORDER`] past the ladder.
#[cfg(test)]
#[must_use]
pub(crate) fn order_for_phase(phase: f64) -> usize {
    ANGULAR_LADDER[rung(phase).unwrap_or(ANGULAR_LADDER.len() - 1)].0
}

/// Orders above a pair's own that a probed pair may escalate to
/// (`sauter_schwab_graded.rs`) before it is integrated on graded boxes.
pub(crate) const ESCALATION: usize = 3;

/// Orders below a pair's own whose static moments open its probe: an order
/// is accepted on the two gaps that end at it (`sauter_schwab_graded.rs`).
pub(crate) const BELOW: usize = 2;

/// Factor on the phase of a probed pair with an element past
/// `sauter_schwab_graded::REGULAR_ASPECT`: the ladder was calibrated on
/// shape-regular pairs, and at the top of the order-7 band such pairs err
/// by up to 8.2e-6 from the oscillation alone (an edge pair of aspects
/// 1.94 and 1.82 at phase 12.99, against 3.3e-6 at 12.0; kwavers #1921),
/// so they take the next order 5 % earlier.
pub(crate) const SHAPED_PHASE: f64 = 1.05;

/// The Sauter–Schwab rules of every angular order from [`BELOW`] below the
/// ladder up to [`ESCALATION`] + 1 orders past the one that the largest
/// phase of a mesh needs (the last one only checks the one below it).
#[derive(Debug, Clone)]
pub(crate) struct SauterSchwabLadder {
    /// `rules[i]` has the order `ANGULAR_LADDER[0].0 − BELOW + i`, or the
    /// single order of a [`SauterSchwabLadder::fixed`] ladder.
    rules: Vec<SauterSchwab>,
    /// Whether pairs may be probed, escalated and graded (not for a fixed
    /// order).
    adaptive: bool,
}

/// The rules for one touching pair: every order of its ladder and the
/// positions of its own order.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PairRules<'a> {
    rules: &'a [SauterSchwab],
    /// The position of the pair's order.
    at: usize,
    /// The position for the phase times [`SHAPED_PHASE`].
    shaped: usize,
    adaptive: bool,
}

impl<'a> PairRules<'a> {
    /// The pair's own order (`shaped`: for a pair past the regular aspect).
    #[must_use]
    pub(crate) fn order(&self, shaped: bool) -> &'a SauterSchwab {
        &self.rules[self.position(shaped)]
    }

    /// The orders from [`BELOW`] below the pair's own (`shaped`: for a
    /// pair past the regular aspect, which is then at position [`BELOW`])
    /// up to [`ESCALATION`] + 1 above it.
    #[must_use]
    pub(crate) fn orders_from(&self, shaped: bool) -> &'a [SauterSchwab] {
        let at = self.position(shaped);
        &self.rules[at.saturating_sub(BELOW)..(at + ESCALATION + 2).min(self.rules.len())]
    }

    /// Whether the pair may leave the plain rule of its order.
    #[must_use]
    pub(crate) fn adaptive(&self) -> bool {
        self.adaptive
    }

    fn position(&self, shaped: bool) -> usize {
        if shaped {
            self.shaped
        } else {
            self.at
        }
    }
}

impl SauterSchwabLadder {
    /// Rules for touching pairs with phase spreads up to `max_phase`.
    ///
    /// # Errors
    /// Returns a numerical error if a Gauss–Legendre rule cannot be built.
    pub(crate) fn new(max_phase: f64) -> KwaversResult<Self> {
        let top = rung(max_phase * SHAPED_PHASE).unwrap_or_else(|| {
            if rung(max_phase).is_none() {
                tracing::warn!(
                    max_phase,
                    max_order = MAX_ORDER,
                    "BEM: touching element pairs with phase k·(D_x + D_y) up to {max_phase:.1} \
                     exceed the Sauter–Schwab rules' accuracy limit; refine the mesh"
                );
            }
            ANGULAR_LADDER.len() - 1
        });
        let first = ANGULAR_LADDER[0].0 - BELOW;
        let rules = (first..=ANGULAR_LADDER[top].0 + ESCALATION + 1)
            .map(SauterSchwab::new)
            .collect::<KwaversResult<_>>()?;
        Ok(Self {
            rules,
            adaptive: true,
        })
    }

    /// A ladder of the single angular order `order` on the whole cube, for
    /// tests against fixed orders.
    #[cfg(test)]
    pub(crate) fn fixed(order: usize) -> KwaversResult<Self> {
        Ok(Self {
            rules: vec![SauterSchwab::new(order)?],
            adaptive: false,
        })
    }

    /// The rules of the lowest order (for pairs that use none).
    #[must_use]
    pub(crate) fn base(&self) -> PairRules<'_> {
        self.pair(0, 0)
    }

    /// The rules for a touching pair with the phase spread `phase`; the
    /// highest of the ladder past its largest phase.
    #[must_use]
    pub(crate) fn for_phase(&self, phase: f64) -> PairRules<'_> {
        let last = ANGULAR_LADDER.len() - 1;
        self.pair(
            rung(phase).unwrap_or(last),
            rung(phase * SHAPED_PHASE).unwrap_or(last),
        )
    }

    fn pair(&self, at: usize, shaped: usize) -> PairRules<'_> {
        // Positions below BELOW of an adaptive ladder are the orders below
        // the first rung.
        let offset = if self.adaptive { BELOW } else { 0 };
        let last = self.rules.len() - 1;
        PairRules {
            rules: &self.rules,
            at: (at + offset).min(last),
            shaped: (shaped + offset).min(last),
            adaptive: self.adaptive,
        }
    }
}

/// One angular point of a reference pair rule: the directions `α`, `β` in
/// `τ̂` with `x̂ = ξα`, `ŷ = ξβ`, and the weight `J(η)·w`, which includes
/// the angular Jacobian of the regularising map (the radial factor ξ³ is
/// integrated in closed form).
pub(crate) type PairPoint = ([f64; 2], [f64; 2], f64);

/// How two triangles touch, for the reference pair rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Touch {
    /// The same triangle twice.
    Coincident,
    /// Triangles sharing the edge `Q₀Q₁`.
    Edge,
    /// Triangles sharing the vertex `Q₀`.
    Vertex,
}

impl Touch {
    /// Number of sub-maps (simplices of `τ̂ × τ̂`) of the relation.
    #[must_use]
    pub(crate) const fn maps(self) -> usize {
        match self {
            Self::Coincident => 6,
            Self::Edge => 5,
            Self::Vertex => 2,
        }
    }

    /// Sub-map `index` (below [`Touch::maps`]) at ξ = 1 and the angular
    /// point `(η₁, η₂, η₃)`: `(α, β, J)` (Sauter & Schwab 2011, §5.2).
    #[must_use]
    pub(crate) fn map(self, index: usize, [e1, e2, e3]: [f64; 3]) -> PairPoint {
        match self {
            // Identical panels: the six simplices around the diagonal x̂ = ŷ.
            Self::Coincident => {
                let jac = e1 * e1 * e2;
                let (x, y) = match index / 2 {
                    0 => ([1.0, 1.0 - e1 + e1 * e2], [1.0 - e1 * e2 * e3, 1.0 - e1]),
                    1 => (
                        [1.0, e1 * (1.0 - e2 + e2 * e3)],
                        [1.0 - e1 * e2, e1 * (1.0 - e2)],
                    ),
                    _ => (
                        [1.0 - e1 * e2 * e3, e1 * (1.0 - e2 * e3)],
                        [1.0, e1 * (1.0 - e2)],
                    ),
                };
                if index % 2 == 0 {
                    (x, y, jac)
                } else {
                    (y, x, jac)
                }
            }
            // Common edge {(s, 0)} in both reference triangles.
            Self::Edge => {
                let base = e1 * e1;
                let rest = base * e2;
                match index {
                    0 => ([1.0, e1 * e3], [1.0 - e1 * e2, e1 * (1.0 - e2)], base),
                    1 => ([1.0, e1], [1.0 - e1 * e2 * e3, e1 * e2 * (1.0 - e3)], rest),
                    2 => ([1.0 - e1 * e2, e1 * (1.0 - e2)], [1.0, e1 * e2 * e3], rest),
                    3 => ([1.0 - e1 * e2 * e3, e1 * e2 * (1.0 - e3)], [1.0, e1], rest),
                    _ => (
                        [1.0 - e1 * e2 * e3, e1 * (1.0 - e2 * e3)],
                        [1.0, e1 * e2],
                        rest,
                    ),
                }
            }
            // Common vertex at the origin of both reference triangles.
            Self::Vertex => {
                let (near, far) = ([1.0, e1], [e2, e2 * e3]);
                if index == 0 {
                    (near, far, e2)
                } else {
                    (far, near, e2)
                }
            }
        }
    }
}

/// Reference pair rules for the three touching relations of two triangles.
#[derive(Debug, Clone)]
pub(crate) struct SauterSchwab {
    /// The tensor rule the points come from, for graded angular boxes.
    pub(crate) cube: AngularRule,
    /// The same triangle twice.
    pub(crate) coincident: Vec<PairPoint>,
    /// Triangles sharing the edge `Q₀Q₁`.
    pub(crate) edge: Vec<PairPoint>,
    /// Triangles sharing the vertex `Q₀`.
    pub(crate) vertex: Vec<PairPoint>,
}

impl SauterSchwab {
    /// Rules from an `order`-point Gauss–Legendre rule in each of η₁, η₂,
    /// η₃.
    ///
    /// # Errors
    /// Returns a numerical error if the Gauss–Legendre rule cannot be built.
    pub(crate) fn new(order: usize) -> KwaversResult<Self> {
        let cube = AngularRule::new(order)?;
        Ok(Self {
            coincident: cube.whole(Touch::Coincident),
            edge: cube.whole(Touch::Edge),
            vertex: cube.whole(Touch::Vertex),
            cube,
        })
    }

    /// The points of the relation `touch`.
    #[must_use]
    pub(crate) fn points(&self, touch: Touch) -> &[PairPoint] {
        match touch {
            Touch::Coincident => &self.coincident,
            Touch::Edge => &self.edge,
            Touch::Vertex => &self.vertex,
        }
    }
}

/// A tensor Gauss–Legendre rule on a box of the angular cube.
#[derive(Debug, Clone)]
pub(crate) struct AngularRule {
    rule: UnitGaussLegendre,
}

impl AngularRule {
    /// `order` points in each η direction.
    ///
    /// # Errors
    /// Returns a numerical error if the Gauss–Legendre rule cannot be built.
    pub(crate) fn new(order: usize) -> KwaversResult<Self> {
        Ok(Self {
            rule: UnitGaussLegendre::new(order)?,
        })
    }

    /// Points per sub-map and box.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.rule.points.len().pow(3)
    }

    /// The points of every sub-map of `touch` on the whole cube.
    #[must_use]
    pub(crate) fn whole(&self, touch: Touch) -> Vec<PairPoint> {
        let mut out = Vec::with_capacity(touch.maps() * self.len());
        for index in 0..touch.maps() {
            self.for_each(touch, index, [[0.0, 1.0]; 3], |p| out.push(p));
        }
        out
    }

    /// Visit the points of sub-map `index` of `touch` with η in the box
    /// `bounds` (`[lo, hi]` per direction), weights scaled by its volume.
    pub(crate) fn for_each<F>(
        &self,
        touch: Touch,
        index: usize,
        bounds: [[f64; 2]; 3],
        mut visit: F,
    ) where
        F: FnMut(PairPoint),
    {
        let along = |d: usize, t: f64| bounds[d][0] + t * (bounds[d][1] - bounds[d][0]);
        let volume: f64 = bounds.iter().map(|[lo, hi]| hi - lo).product();
        let points = &self.rule.points;
        for &(t1, w1) in points {
            for &(t2, w2) in points {
                for &(t3, w3) in points {
                    let eta = [along(0, t1), along(1, t2), along(2, t3)];
                    let (x, y, jac) = touch.map(index, eta);
                    visit((x, y, jac * w1 * w2 * w3 * volume));
                }
            }
        }
    }
}

/// Below this κ the radial moments are summed as a power series and
/// recurred downwards, above it recurred upwards from `I₀`. Upwards each
/// step multiplies the rounding by at most m/κ, so `I₄` carries at most
/// 4!/κ⁴ = 384 times the rounding of `I₀` (whose cos κ − 1 loses a digit
/// there; below 1e-12 relative in all) at the switch; downwards each step
/// damps it by κ/m. The switch is low so that
/// the branch is mostly predictable: most points of a pair sit on one side.
const SERIES_LIMIT: f64 = 0.5;

/// Terms of the series of `I₄`: `1/(n! (n + 5))` for n below 16, enough
/// for κ < [`SERIES_LIMIT`] (κ¹⁶/16! < 1e-18).
const SERIES: [f64; 16] = {
    let mut out = [0.0; 16];
    let mut factorial = 1.0;
    let mut n = 0;
    while n < 16 {
        out[n] = 1.0 / (factorial * (n as f64 + 5.0));
        n += 1;
        factorial *= n as f64;
    }
    out
};

/// The radial moments `I_m(κ) = ∫₀¹ ξ^m e^{iκξ} dξ` for m = 1..=4 (the
/// kernels need no `I₀`), as `[I₁, I₂, I₃, I₄]`; `inverse` is 1/κ, which
/// callers form from the 1/ρ they need anyway (κ = kρ), so the recurrence
/// takes no division.
///
/// Integration by parts gives `I_m = (e^{iκ} − m I_{m−1})/(iκ)` from
/// `I₀ = (e^{iκ} − 1)/(iκ)` (Gradshteyn & Ryzhik 2007, 2.321.2), which
/// loses digits like m!/κ^m for small κ; there `I₄ = Σ_n (iκ)^n / (n!
/// (n + 5))` is summed and the recurrence run downwards,
/// `I_{m−1} = (e^{iκ} − iκ I_m)/m`.
#[inline]
#[must_use]
pub(crate) fn radial_moments(kappa: f64, inverse: f64) -> [Complex64; 4] {
    let (sin, cos) = kappa.sin_cos();
    let phase = Complex64::new(cos, sin);
    let ik = Complex64::new(0.0, kappa);
    if kappa.abs() < SERIES_LIMIT {
        // Horner in κ² over the even (real) and odd (imaginary) terms.
        let k2 = kappa * kappa;
        let (mut re, mut im) = (0.0, 0.0);
        for j in (0..SERIES.len() / 2).rev() {
            re = SERIES[2 * j] - k2 * re;
            im = SERIES[2 * j + 1] - k2 * im;
        }
        let i4 = Complex64::new(re, kappa * im);
        let i3 = (phase - ik * i4) * 0.25;
        let i2 = (phase - ik * i3) * (1.0 / 3.0);
        let i1 = (phase - ik * i2) * 0.5;
        return [i1, i2, i3, i4];
    }
    let inverse = Complex64::new(0.0, -inverse);
    let i0 = (phase - 1.0) * inverse;
    let i1 = (phase - i0) * inverse;
    let i2 = (phase - i1 * 2.0) * inverse;
    let i3 = (phase - i2 * 3.0) * inverse;
    let i4 = (phase - i3 * 4.0) * inverse;
    [i1, i2, i3, i4]
}

#[cfg(test)]
#[path = "tests_sauter_schwab.rs"]
mod tests;
