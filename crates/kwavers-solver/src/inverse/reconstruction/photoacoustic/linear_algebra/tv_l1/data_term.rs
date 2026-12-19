//! The least-squares data term of the TV problem and a rigorous bound on
//! the rounding error of its evaluated gradient (kwavers#1522).
//!
//! The solver evaluates `∇f(x) = AᵀA·x − Aᵀb` as `fl(AᵀA·x) − fl(Aᵀb)`.
//! Each evaluated component is a sum of at most `K` products, so in any
//! summation order, with or without fused multiply-add,
//! `|fl(xᵀy) − xᵀy| ≤ γ_K·|x|ᵀ|y|` with `γ_K = K·u/(1 − K·u)` (Higham 2002,
//! *Accuracy and Stability of Numerical Algorithms*, 2nd ed., Lemma 3.1 and
//! the inner-product bound of §3.1). Hence
//!
//! - `|fl(Aᵀb) − Aᵀb| ≤ γ_K·|A|ᵀ|b|`;
//! - sparse `p̂ = fl(A·x)`, then `fl(Aᵀp̂)`: the error is at most
//!   `γ_K|A|ᵀ|p̂| + |A|ᵀ|p̂ − A·x| ≤ γ_K(2 + γ_K)·|A|ᵀ|A||x|`;
//! - dense `Ĥ = fl(AᵀA)` (§3.5), then `fl(Ĥ·x)`: the same bound.
//!
//! Without compensated summation a cancelling `Aᵀb` (for example rows
//! `2⁵⁴, 1, −2⁵⁴`) can round to zero while the exact gradient is −1, so a
//! certificate that trusts the rounded normal equations claims a false
//! stationary point. The solver adds this bound to its convergence
//! certificate and declines to certify when the bound alone exceeds the
//! tolerance.

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, ArrayView1};

use super::super::super::time_of_flight::SparseTof;

/// Unit roundoff of binary64.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// `γ_k = k·u / (1 − k·u)` (Higham 2002, Lemma 3.1); infinite once
/// `k·u ≥ 1`, where no bound of this form exists.
fn gamma(terms: usize) -> f64 {
    let scaled = terms as f64 * UNIT_ROUNDOFF;
    if scaled < 1.0 {
        scaled / (1.0 - scaled)
    } else {
        f64::INFINITY
    }
}

/// A linear map evaluated into a caller-owned output vector.
pub(super) trait VectorMap: FnMut(&Array1<f64>, &mut Array1<f64>) {}
impl<T: FnMut(&Array1<f64>, &mut Array1<f64>)> VectorMap for T {}

/// The normal-equation view of `½‖A·x − b‖²` that the TV solver iterates
/// on, together with what it needs to bound the gradient's rounding error.
pub(super) struct DataTerm<F, G> {
    /// Evaluated `Aᵀb`.
    pub(super) atb: Array1<f64>,
    /// Upper bound on `λ_max(AᵀA)`.
    pub(super) lipschitz: f64,
    /// Evaluates `AᵀA·x` into the second argument.
    pub(super) apply_normal: F,
    /// Evaluates `|A|ᵀ(|A|·v)` for a nonnegative `v` into the second argument.
    apply_abs_normal: G,
    /// `|A|ᵀ|b|`.
    abs_atb: Array1<f64>,
    /// Most products summed in any evaluated component of `AᵀA·x` or `Aᵀb`;
    /// zero when both are evaluated exactly.
    terms: usize,
    magnitude: Array1<f64>,
    absolute: Array1<f64>,
}

impl<F, G: VectorMap> DataTerm<F, G> {
    pub(super) fn new(
        [atb, abs_atb]: [Array1<f64>; 2],
        lipschitz: f64,
        terms: usize,
        apply_normal: F,
        apply_abs_normal: G,
    ) -> Self {
        let n = atb.len();
        Self {
            atb,
            lipschitz,
            apply_normal,
            apply_abs_normal,
            abs_atb,
            terms,
            magnitude: Array1::zeros(n),
            absolute: Array1::zeros(n),
        }
    }

    /// Upper bound on `‖fl(AᵀA·x) − fl(Aᵀb) − ∇f(x)‖₂`, the componentwise
    /// bound `γ_K·((2 + γ_K)·|A|ᵀ|A||x| + |A|ᵀ|b|)` of the module docs. It is
    /// itself evaluated from nonnegative terms, with relative error below
    /// `γ_{2K+3}`; the factor two covers that. Infinite where no bound of
    /// this form exists.
    pub(super) fn gradient_error_bound(&mut self, x: &Array1<f64>) -> f64 {
        if self.terms == 0 {
            return 0.0;
        }
        let gamma = gamma(self.terms);
        if !gamma.is_finite() {
            return f64::INFINITY;
        }
        for (magnitude, &value) in self.magnitude.iter_mut().zip(x.iter()) {
            *magnitude = value.abs();
        }
        (self.apply_abs_normal)(&self.magnitude, &mut self.absolute);
        let curvature = 2.0 + gamma;
        self.absolute
            .iter()
            .zip(self.abs_atb.iter())
            .map(|(&normal, &data)| 2.0 * gamma * curvature.mul_add(normal, data))
            .fold(0.0_f64, f64::hypot)
    }
}

/// The data term of the physical sparse projector, in `O(nnz + m + n)`
/// storage and work per application; neither `A` nor `AᵀA` is densified.
///
/// # Errors
/// Returns `Err` if the curvature or `Aᵀb` is not finite.
pub(super) fn sparse<'a>(
    a: &'a SparseTof,
    b: &ArrayView1<f64>,
) -> KwaversResult<DataTerm<impl VectorMap + 'a, impl VectorMap + 'a>> {
    let [m, n] = a.shape();
    let packed = Array1::from_shape_fn([m], |[i]| b[i]);
    let mut atb = Array1::zeros(n);
    a.transpose(&packed, &mut atb);

    // For any real A, ‖AᵀA‖₂ ≤ ‖|A|ᵀ|A|‖∞. For the physical nonnegative
    // projector this is exactly the old normal-matrix infinity-norm bound.
    // The same pass counts the products summed per row and per column.
    let mut curvature = Array1::<f64>::zeros(n);
    let mut abs_atb = Array1::<f64>::zeros(n);
    let mut column_terms = vec![0_usize; n];
    let mut terms = 0;
    for row in 0..m {
        let row_sum = a.row(row).map(|(_, value)| value.abs()).sum::<f64>();
        for (column, coefficient) in a.row(row) {
            curvature[column] += coefficient.abs() * row_sum;
            abs_atb[column] += coefficient.abs() * packed[row].abs();
            column_terms[column] += 1;
        }
        terms = a.row(row).count().max(terms);
    }
    terms = column_terms.into_iter().fold(terms, usize::max);
    if curvature
        .iter()
        .chain(atb.iter())
        .any(|value| !value.is_finite())
    {
        return Err(KwaversError::InvalidInput(
            "TV normal equations must be finite".to_owned(),
        ));
    }
    let lipschitz = curvature.iter().copied().fold(0.0_f64, f64::max);
    let mut projected = Array1::<f64>::zeros(m);
    let mut abs_projected = Array1::<f64>::zeros(m);
    Ok(DataTerm::new(
        [atb, abs_atb],
        lipschitz,
        terms,
        move |x: &Array1<f64>, gradient: &mut Array1<f64>| {
            a.forward(x, &mut projected);
            a.transpose(&projected, gradient);
        },
        move |v: &Array1<f64>, out: &mut Array1<f64>| {
            for (row, value) in abs_projected.iter_mut().enumerate() {
                *value = a.row(row).map(|(column, w)| w.abs() * v[column]).sum();
            }
            for value in out.iter_mut() {
                *value = 0.0;
            }
            for (row, &value) in abs_projected.iter().enumerate() {
                for (column, w) in a.row(row) {
                    out[column] += w.abs() * value;
                }
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_matches_its_definition_and_saturates() {
        assert_eq!(gamma(0), 0.0);
        let three = 3.0 * UNIT_ROUNDOFF;
        assert_eq!(gamma(3), three / (1.0 - three));
        assert_eq!(gamma(usize::MAX), f64::INFINITY);
    }

    #[test]
    fn exact_evaluation_has_no_rounding_bound() {
        let ones = Array1::from_shape_vec([2], vec![1.0, 1.0]).unwrap();
        let mut exact = DataTerm::new(
            [ones.clone(), ones.clone()],
            1.0,
            0,
            (),
            |_: &Array1<f64>, _: &mut Array1<f64>| unreachable!(),
        );
        assert_eq!(exact.gradient_error_bound(&ones), 0.0);
    }
}
