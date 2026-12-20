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
//! # Order
//!
//! The angular integrand is the static factor above (complex poles about ½
//! from the cube) times `I_m(kρ(η))`, which oscillates like e^{ikρ} with ρ
//! up to D_x + D_y. [`SauterSchwabLadder`] gives each pair the lowest
//! angular order n ≥ [`BASE_ORDER`] whose Gauss–Legendre degree 2n − 1
//! meets the phase model of `triangle_rules.rs` at the phase
//! k·(D_x + D_y), up to [`MAX_ORDER`] (phase ≈ 32.9); past it the order
//! stays at [`MAX_ORDER`] and assembly logs a warning.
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
use super::triangle_rules::gauss_legendre_order;

/// Gauss–Legendre order of the rules for pairs with little phase to resolve.
pub(crate) const BASE_ORDER: usize = 5;
/// Highest order given to a touching pair (phase k·(D_x + D_y) ≈ 32.9 at
/// the tolerance, about 0.4 elements per wavelength).
pub(crate) const MAX_ORDER: usize = 16;

/// The lowest angular Gauss–Legendre order n ≥ [`BASE_ORDER`] whose rules
/// resolve a touching pair with the phase spread `phase` = k·(D_x + D_y):
/// the n-point rule is exact to degree 2n − 1 in each angular direction, so
/// the model error is ε(2n − 1, phase) (`triangle_rules.rs`). At most
/// [`MAX_ORDER`].
#[must_use]
pub(crate) fn order_for_phase(phase: f64) -> usize {
    gauss_legendre_order(phase, BASE_ORDER..=MAX_ORDER).unwrap_or(MAX_ORDER)
}

/// The Sauter–Schwab rules of every order from [`BASE_ORDER`] up to the one
/// the largest phase of a mesh needs.
#[derive(Debug, Clone)]
pub(crate) struct SauterSchwabLadder {
    rules: Vec<SauterSchwab>,
}

impl SauterSchwabLadder {
    /// Rules for touching pairs with phase spreads up to `max_phase`.
    ///
    /// # Errors
    /// Returns a numerical error if a Gauss–Legendre rule cannot be built.
    pub(crate) fn new(max_phase: f64) -> KwaversResult<Self> {
        if gauss_legendre_order(max_phase, BASE_ORDER..=MAX_ORDER).is_none() {
            tracing::warn!(
                max_phase,
                max_order = MAX_ORDER,
                "BEM: touching element pairs with phase k·(D_x + D_y) up to {max_phase:.1} exceed \
                 the Sauter–Schwab rules' accuracy limit; refine the mesh"
            );
        }
        let rules = (BASE_ORDER..=order_for_phase(max_phase))
            .map(SauterSchwab::new)
            .collect::<KwaversResult<_>>()?;
        Ok(Self { rules })
    }

    /// The [`BASE_ORDER`] rules.
    #[must_use]
    pub(crate) fn base(&self) -> &SauterSchwab {
        &self.rules[0]
    }

    /// The rules for a touching pair with the phase spread `phase`.
    #[must_use]
    pub(crate) fn for_phase(&self, phase: f64) -> &SauterSchwab {
        let index = order_for_phase(phase) - BASE_ORDER;
        &self.rules[index.min(self.rules.len() - 1)]
    }
}

/// One angular point of a reference pair rule: the directions `α`, `β` in
/// `τ̂` with `x̂ = ξα`, `ŷ = ξβ`, and the weight `J(η)·w`, which includes
/// the angular Jacobian of the regularising map (the radial factor ξ³ is
/// integrated in closed form).
pub(crate) type PairPoint = ([f64; 2], [f64; 2], f64);

/// Reference pair rules for the three touching relations of two triangles.
#[derive(Debug, Clone)]
pub(crate) struct SauterSchwab {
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
        let rule = UnitGaussLegendre::new(order)?;
        let mut out = Self {
            coincident: Vec::new(),
            edge: Vec::new(),
            vertex: Vec::new(),
        };
        for &(e1, w1) in &rule.points {
            for &(e2, w2) in &rule.points {
                for &(e3, w3) in &rule.points {
                    let w = w1 * w2 * w3;
                    push_coincident(&mut out.coincident, [e1, e2, e3], w);
                    push_edge(&mut out.edge, [e1, e2, e3], w);
                    push_vertex(&mut out.vertex, [e1, e2, e3], w);
                }
            }
        }
        Ok(out)
    }
}

/// Sauter & Schwab (2011) §5.2 at ξ = 1, identical panels: the six
/// simplices of `τ̂ × τ̂` around the diagonal `x̂ = ŷ`.
fn push_coincident(out: &mut Vec<PairPoint>, [e1, e2, e3]: [f64; 3], w: f64) {
    let jac = w * e1 * e1 * e2;
    let a = [1.0, 1.0 - e1 + e1 * e2];
    let b = [1.0 - e1 * e2 * e3, 1.0 - e1];
    let c = [1.0, e1 * (1.0 - e2 + e2 * e3)];
    let d = [1.0 - e1 * e2, e1 * (1.0 - e2)];
    let e = [1.0 - e1 * e2 * e3, e1 * (1.0 - e2 * e3)];
    let f = [1.0, e1 * (1.0 - e2)];
    out.extend([
        (a, b, jac),
        (b, a, jac),
        (c, d, jac),
        (d, c, jac),
        (e, f, jac),
        (f, e, jac),
    ]);
}

/// Sauter & Schwab (2011) §5.2 at ξ = 1, common edge: the common edge is
/// `{(s, 0)}` in both reference triangles.
fn push_edge(out: &mut Vec<PairPoint>, [e1, e2, e3]: [f64; 3], w: f64) {
    let base = w * e1 * e1;
    let rest = base * e2;
    out.extend([
        ([1.0, e1 * e3], [1.0 - e1 * e2, e1 * (1.0 - e2)], base),
        ([1.0, e1], [1.0 - e1 * e2 * e3, e1 * e2 * (1.0 - e3)], rest),
        ([1.0 - e1 * e2, e1 * (1.0 - e2)], [1.0, e1 * e2 * e3], rest),
        ([1.0 - e1 * e2 * e3, e1 * e2 * (1.0 - e3)], [1.0, e1], rest),
        (
            [1.0 - e1 * e2 * e3, e1 * (1.0 - e2 * e3)],
            [1.0, e1 * e2],
            rest,
        ),
    ]);
}

/// Sauter & Schwab (2011) §5.2 at ξ = 1, common vertex: the common vertex
/// is the origin of both reference triangles.
fn push_vertex(out: &mut Vec<PairPoint>, [e1, e2, e3]: [f64; 3], w: f64) {
    let jac = w * e2;
    let near = [1.0, e1];
    let far = [e2, e2 * e3];
    out.extend([(near, far, jac), (far, near, jac)]);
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
