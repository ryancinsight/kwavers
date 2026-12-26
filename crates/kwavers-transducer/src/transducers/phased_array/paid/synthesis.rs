//! Drive synthesis: focal-superposition initialization (§3.1.1) and
//! the regularized alternating-phase least squares of Supp. S-1.
//!
//! The optimizer minimizes, at each iteration `j`, the objective
//!
//! ```text
//! L_j(u) = || W^{1/2} (H u - p_{target,j}) ||^2
//!          + lambda_var || P (H u - p_{target,j}) ||^2
//!          + lambda_smooth u^dagger D u
//!          + lambda_init || u - u_0 ||^2                       (Eq. S-1.6)
//! ```
//!
//! where `p_{target,j} = a_t . exp(i phi_j)` carries the phase of the
//! current field (Eq. S-1.5), `D` is the second-difference aperture
//! smoothing matrix (Eq. S-1.1), `W` weights on-target points 1 and
//! off-target points `w_bg` (Eq. S-1.3), and `P` extracts the
//! on-target field minus its mean (Eq. S-1.4). Setting the gradient
//! to zero gives the fixed normal equations of Algorithm 1,
//!
//! ```text
//! A u_{j+1} = b_j,
//! A = H^dagger M H + lambda_smooth D + lambda_init I,   M = W + lambda_var P^dagger P,
//! b_j = H^dagger M p_{target,j} + lambda_init u_0,      (Eqs. S-1.7..S-1.10)
//! ```
//!
//! `A` is Hermitian positive definite whenever `lambda_init > 0`
//! (the paper's value is `1e-5`), so it is inverted once through the
//! leto-ops complex solver home and each iteration is a matvec.
//! `M` is never formed: it acts on a field vector as the diagonal
//! weight `W` plus the on-target centering of `P^dagger P`.

use eunomia::Complex;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use leto::Array2;

use super::metrics::validate_amplitude;
use super::operator::{element_response, PaidArraySpec, PropagationOperator};

/// Cosine fraction of the Tukey apodization of §3.1.1.
const TUKEY_COSINE_FRACTION: f64 = 0.25;

/// Regularization and stopping parameters of the synthesis
/// (Table S-1.1 for the paper's values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaidParameters {
    /// Aperture smoothing weight `lambda_smooth`.
    pub lambda_smooth: f64,
    /// Initial-guess anchor weight `lambda_init`.
    pub lambda_init: f64,
    /// On-target uniformity weight `lambda_var`.
    pub lambda_var: f64,
    /// Relative off-target penalty `w_bg`.
    pub background_weight: f64,
    /// Stopping tolerance `delta` on the relative drive change.
    pub tolerance: f64,
    /// Iteration limit `K`.
    pub max_iterations: usize,
}

impl PaidParameters {
    /// The parameter set of Table S-1.1, as used in the paper.
    #[must_use]
    pub fn paper() -> Self {
        Self {
            lambda_smooth: 1e-2,
            lambda_init: 1e-5,
            lambda_var: 1e1,
            background_weight: 0.8,
            tolerance: 1e-7,
            max_iterations: 10_000,
        }
    }

    fn validate(&self) -> KwaversResult<()> {
        for (name, value) in [
            ("lambda_smooth", self.lambda_smooth),
            ("lambda_init", self.lambda_init),
            ("lambda_var", self.lambda_var),
            ("background_weight", self.background_weight),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
                    format!("PAID parameter {name} must be finite and non-negative, got {value}"),
                )));
            }
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
                format!(
                    "PAID tolerance must be positive and finite, got {}",
                    self.tolerance
                ),
            )));
        }
        if self.max_iterations == 0 {
            return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
                "PAID max_iterations must be at least 1".to_owned(),
            )));
        }
        Ok(())
    }
}

impl Default for PaidParameters {
    fn default() -> Self {
        Self::paper()
    }
}

/// The result of a PAID drive synthesis for one frequency component.
#[derive(Debug, Clone)]
pub struct PaidDesign {
    /// Designed per-element complex normal velocities.
    pub drives: Vec<Complex<f64>>,
    /// Realized field `H u` at the design points.
    pub field: Vec<Complex<f64>>,
    /// Iterations performed.
    pub iterations: usize,
    /// True iff the iteration stopped on the `delta` criterion of
    /// Algorithm 1 rather than the iteration limit.
    pub converged: bool,
    /// Final relative amplitude residual `|| |H u| - a_t || / ||a_t||`.
    pub amplitude_residual: f64,
}

/// Focal-superposition initial guess `u_0` (§3.1.1), in the reduced
/// form this slice implements.
///
/// `centerline` is the target region's centerline as ordered
/// `(x, z)` samples in metres (the paper samples it at 400 µm after
/// skeletonization; skeletonization itself is an image-processing
/// capability outside this slice, so the centerline is an input —
/// for the curved-push targets of §4.2 it is the arc itself).
/// `weights` carries the target amplitude sampled at each centerline
/// point. At each sample, the local tangent defines the aperture
/// normal line; the elements it activates are those within the
/// specified `f_number` cone about the line's aperture intersection.
/// A point source at the sample is back-propagated to the transducer
/// face — phase conjugation of the Eq. 3 kernel, the discrete
/// counterpart of the paper's angular-spectrum backpropagation under
/// the same operator — sampled on the active elements, and apodized
/// with a Tukey window of cosine fraction 0.25. Contributions of all
/// focal points are summed (§3.1.1). A focal point whose cone
/// activates no element falls back to its nearest element, so every
/// sample contributes.
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for mismatched or empty inputs,
/// a non-positive `f_number`, or a degenerate centerline segment;
/// `KwaversError::Config` if a centerline point lies on the aperture.
pub fn focal_superposition_initial_guess(
    spec: &PaidArraySpec,
    centerline: &[[f64; 2]],
    weights: &[f64],
    f_number: f64,
) -> KwaversResult<Vec<Complex<f64>>> {
    if centerline.is_empty() || centerline.len() != weights.len() {
        return Err(KwaversError::Numerical(NumericalError::MatrixDimension {
            operation: "PAID focal superposition".to_owned(),
            expected: "one weight per centerline point".to_owned(),
            actual: format!("{} points, {} weights", centerline.len(), weights.len()),
        }));
    }
    if !f_number.is_finite() || f_number <= 0.0 {
        return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
            format!("F-number must be positive and finite, got {f_number}"),
        )));
    }
    let centers = spec.element_centers();
    let mut drives = vec![Complex::new(0.0, 0.0); spec.element_count];
    for (j, point) in centerline.iter().enumerate() {
        if !weights[j].is_finite() || weights[j] < 0.0 {
            return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
                format!("centerline weight at {j} must be finite and non-negative"),
            )));
        }
        if weights[j] == 0.0 {
            continue;
        }
        let tangent = centerline_tangent(centerline, j)?;
        // Aperture-normal line: through the focal point along the
        // centerline normal n = (-t_z, t_x); find its z = 0 crossing.
        let normal = [-tangent[1], tangent[0]];
        let x_hit = if normal[1].abs() < 1e-12 {
            point[0]
        } else {
            point[0] - point[1] * normal[0] / normal[1]
        };
        let half_width = 0.5 * point[1] / f_number;
        let mut active: Vec<usize> = (0..spec.element_count)
            .filter(|&n| (centers[n] - x_hit).abs() <= half_width)
            .collect();
        if active.is_empty() {
            let nearest = (0..spec.element_count)
                .min_by(|&a, &b| {
                    (centers[a] - x_hit)
                        .abs()
                        .total_cmp(&(centers[b] - x_hit).abs())
                })
                .ok_or_else(|| {
                    KwaversError::Numerical(NumericalError::InvalidOperation(
                        "array has no elements".to_owned(),
                    ))
                })?;
            active.push(nearest);
        }
        let row = element_response(spec, *point)?;
        let count = active.len();
        for (rank, &n) in active.iter().enumerate() {
            let xi = if count == 1 {
                0.5
            } else {
                rank as f64 / (count - 1) as f64
            };
            let window = leto_ops::application::signal::tukey(xi, TUKEY_COSINE_FRACTION);
            drives[n] += row[n].conj() * (weights[j] * window);
        }
    }
    Ok(drives)
}

/// Unit tangent of the centerline polyline at sample `j` (central
/// differences, one-sided at the ends).
fn centerline_tangent(centerline: &[[f64; 2]], j: usize) -> KwaversResult<[f64; 2]> {
    let last = centerline.len() - 1;
    let (a, b) = if centerline.len() == 1 {
        return Ok([1.0, 0.0]);
    } else if j == 0 {
        (centerline[0], centerline[1])
    } else if j == last {
        (centerline[last - 1], centerline[last])
    } else {
        (centerline[j - 1], centerline[j + 1])
    };
    let d = [b[0] - a[0], b[1] - a[1]];
    let norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
            format!("degenerate centerline segment at sample {j}"),
        )));
    }
    Ok([d[0] / norm, d[1] / norm])
}

