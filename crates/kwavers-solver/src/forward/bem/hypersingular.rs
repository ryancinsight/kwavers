//! Self-element integrals at an interior collocation point: the Guiggiani
//! finite part of the hypersingular operator.
//!
//! On a flat triangle e containing the collocation point x (with x strictly
//! inside, as in discontinuous collocation), n_x = n_y and (y − x)·n = 0, so
//! K = K' = 0 there and the hypersingular kernel reduces to
//! ```text
//!   T(x, y) = e^{ikR}(1 − ikR)/(4πR³)
//!           = 1/(4πR³)  +  [e^{ikR}(1 − ikR) − 1]/(4πR³),
//! ```
//! where the bracket is O(R²), so the second term is only weakly singular.
//!
//! # Finite part of the static term (Guiggiani et al. 1992)
//!
//! Guiggiani, Krishnasamy, Rudolphi & Rizzo (1992, *J. Appl. Mech.*
//! 59:604–614, eqs. 22–28) show that the limit x → Γ of the normal derivative
//! of the double-layer potential, with the ½q jump kept as the free term, is
//! the Hadamard finite part over a vanishing *circle* around x. In polar
//! coordinates (ρ, θ) about x on the flat element, a linear density
//! `φ(y) = φ(x) + ρ ∇φ·e_θ` gives
//! ```text
//!   FP ∫ φ/(4πR³) dA = (1/4π) ∫₀^{2π} [ −φ(x)/ρ̂(θ) + (∇φ·e_θ) ln ρ̂(θ) ] dθ,
//! ```
//! ρ̂(θ) the distance from x to the element boundary along θ. The 1/ε term
//! of the circle and the `ln ε` term (∫ ∇φ·e_θ dθ = 0) drop out exactly.
//! In the Duffy parameters of `singular.rs` (θ ↔ t on each sub-triangle,
//! dθ = 2A_sub/L² dt, ρ̂ = L(t) = |e(t) − x|) this is
//! ```text
//!   Σ_sub ∫₀¹ 2A_sub/(4π L³) · [ −λ_m(x) + (λ_m(e(t)) − λ_m(x)) ln L ] dt,
//! ```
//! a smooth one-dimensional integral per sub-triangle. Check: for a disk of
//! radius a the formula gives −1/(2a), the z-derivative of the disk's
//! double-layer potential at its centre.

use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_math::fft::Complex64;

use super::geometry::{norm_sq, sub};
use super::green::green_helmholtz;
use super::kernels::{HYPERSINGULAR, SINGLE};
use super::singular::{duffy_moments, duffy_triangles, ApexLocation, UnitGaussLegendre};

/// Barycentric moments `[S, K, K', T]` over a flat element of an interior
/// collocation point `x`: S by the Duffy rule, K = K' = 0 exactly, and T as
/// the Guiggiani finite part plus the weakly singular dynamic remainder.
pub(crate) fn self_element_moments(
    k: f64,
    nodes: [[f64; 3]; 3],
    x: [f64; 3],
    rule: &UnitGaussLegendre,
) -> [[Complex64; 3]; 4] {
    let apex = ApexLocation::Interior(x);
    let [single, dynamic] = duffy_moments(
        |y| {
            let (g, _) = green_helmholtz(k, x, y);
            let r = norm_sq(sub(y, x)).sqrt();
            [g, hypersingular_remainder(k, r)]
        },
        nodes,
        apex,
        rule,
    );
    let static_fp = static_finite_part(nodes, x, rule);
    let mut out = [[Complex64::ZERO; 3]; 4];
    out[SINGLE] = single;
    for m in 0..3 {
        out[HYPERSINGULAR][m] = dynamic[m] + static_fp[m];
    }
    out
}

/// Guiggiani finite part `FP ∫_e λ_m(y)/(4π|y − x|³) dA` for x inside e.
pub(crate) fn static_finite_part(
    nodes: [[f64; 3]; 3],
    x: [f64; 3],
    rule: &UnitGaussLegendre,
) -> [Complex64; 3] {
    let mut out = [0.0; 3];
    for tri in duffy_triangles(nodes, ApexLocation::Interior(x)) {
        for (t, wt) in tri.angular_points(rule) {
            let (e, lambda_e) = tri.edge_point(t);
            let l = norm_sq(sub(e, x)).sqrt();
            let scale = tri.twice_area / (FOUR_PI * l * l * l) * wt;
            let ln_l = l.ln();
            for m in 0..3 {
                let slope = lambda_e[m] - tri.lambda_apex[m];
                out[m] += scale * slope.mul_add(ln_l, -tri.lambda_apex[m]);
            }
        }
    }
    out.map(|v| Complex64::new(v, 0.0))
}

/// `[e^{ikR}(1 − ikR) − 1]/(4πR³)`, the weakly singular part of T on a flat
/// element. Below kR = 0.1 the series `Σ_{n≥2} (ikR)^n (1 − n)/n!` avoids the
/// cancellation of the closed form.
fn hypersingular_remainder(k: f64, r: f64) -> Complex64 {
    let z = k * r;
    let numerator = if z < 0.1 {
        let iz = Complex64::new(0.0, z);
        let mut power = iz;
        let mut factorial = 1.0;
        let mut sum = Complex64::ZERO;
        for n in 2..=10 {
            power *= iz;
            factorial *= n as f64;
            sum += power * ((1.0 - n as f64) / factorial);
        }
        sum
    } else {
        Complex64::new(0.0, z).exp() * Complex64::new(1.0, -z) - 1.0
    };
    numerator / (FOUR_PI * r * r * r)
}

#[cfg(test)]
#[path = "hypersingular_tests.rs"]
mod tests;
