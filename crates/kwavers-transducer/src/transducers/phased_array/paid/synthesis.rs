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

/// The `M = W + lambda_var P^dagger P` action of Eq. S-1.7 on a field
/// vector, without forming `M`.
struct MetricAction {
    on_target: Vec<bool>,
    target_count: usize,
    background_weight: f64,
    lambda_var: f64,
}

impl MetricAction {
    fn new(amplitude: &[f64], params: &PaidParameters) -> Self {
        let on_target: Vec<bool> = amplitude.iter().map(|a| *a > 0.0).collect();
        let target_count = on_target.iter().filter(|flag| **flag).count();
        Self {
            on_target,
            target_count,
            background_weight: params.background_weight,
            lambda_var: params.lambda_var,
        }
    }

    fn apply(&self, field: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let mut out: Vec<Complex<f64>> = field
            .iter()
            .zip(&self.on_target)
            .map(|(value, on)| {
                if *on {
                    *value
                } else {
                    *value * self.background_weight
                }
            })
            .collect();
        if self.lambda_var > 0.0 && self.target_count > 0 {
            let mut mean = Complex::new(0.0, 0.0);
            for (value, on) in field.iter().zip(&self.on_target) {
                if *on {
                    mean += *value;
                }
            }
            mean /= self.target_count as f64;
            for (index, on) in self.on_target.iter().enumerate() {
                if *on {
                    out[index] += (field[index] - mean) * self.lambda_var;
                }
            }
        }
        out
    }
}

/// Run the alternating-phase synthesis of Algorithm 1 for one
/// frequency component, starting from `initial_drives` (typically the
/// focal-superposition guess).
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for invalid parameters or
/// targets, length mismatches, or a singular normal-equations matrix
/// (possible when `lambda_init = 0` removes the anchor and the
/// weighted Gram matrix is rank-deficient).
pub fn synthesize_paid(
    operator: &PropagationOperator,
    target_amplitude: &[f64],
    initial_drives: &[Complex<f64>],
    params: &PaidParameters,
) -> KwaversResult<PaidDesign> {
    params.validate()?;
    let target_norm_sq = validate_amplitude(operator, target_amplitude)?;
    if initial_drives.len() != operator.element_count() {
        return Err(KwaversError::Numerical(NumericalError::MatrixDimension {
            operation: "PAID synthesis".to_owned(),
            expected: format!("{} initial drives", operator.element_count()),
            actual: format!("{} initial drives", initial_drives.len()),
        }));
    }
    let ne = operator.element_count();
    let h = operator.matrix();
    let action = MetricAction::new(target_amplitude, params);

    // A = H^dagger M H + lambda_smooth D + lambda_init I (Eq. S-1.9),
    // assembled column by column through the M action.
    let mut a_matrix = Array2::from_elem([ne, ne], Complex::new(0.0, 0.0));
    for n in 0..ne {
        let column: Vec<Complex<f64>> = (0..operator.point_count()).map(|m| h[[m, n]]).collect();
        let weighted = action.apply(&column);
        let back = operator.adjoint(&weighted);
        for i in 0..ne {
            a_matrix[[i, n]] = back[i];
        }
    }
    for i in 0..ne {
        for j in 0..ne {
            let d_ij = if i == j {
                2.0
            } else if i.abs_diff(j) == 1 {
                -1.0
            } else {
                0.0
            };
            a_matrix[[i, j]] += Complex::new(params.lambda_smooth * d_ij, 0.0);
        }
        a_matrix[[i, i]] += Complex::new(params.lambda_init, 0.0);
    }
    let a_inv = leto_ops::complex_inv(&a_matrix).map_err(|err| {
        KwaversError::Numerical(NumericalError::InvalidOperation(format!(
            "PAID normal equations are singular: {err}"
        )))
    })?;

    // Alternating-phase iteration (Algorithm 1).
    let mut drives = initial_drives.to_vec();
    let mut iterations = 0_usize;
    let mut converged = false;
    for j in 0..params.max_iterations {
        let field = operator.field(&drives);
        let phased: Vec<Complex<f64>> = field
            .iter()
            .zip(target_amplitude)
            .map(|(p, a)| {
                let phase = p.arg();
                Complex::new(a * phase.cos(), a * phase.sin())
            })
            .collect();
        let weighted = action.apply(&phased);
        let mut rhs = operator.adjoint(&weighted);
        for (slot, u0) in rhs.iter_mut().zip(initial_drives) {
            *slot += *u0 * params.lambda_init;
        }
        // u_{j+1} = A^{-1} b_j.
        let mut next = vec![Complex::new(0.0, 0.0); ne];
        for i in 0..ne {
            let mut acc = Complex::new(0.0, 0.0);
            for n in 0..ne {
                acc += a_inv[[i, n]] * rhs[n];
            }
            next[i] = acc;
        }
        let delta: f64 = drives
            .iter()
            .zip(&next)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let scale: f64 = drives.iter().map(|u| u.norm_sqr()).sum::<f64>().sqrt();
        drives = next;
        iterations = j + 1;
        let relative = if scale > 0.0 { delta / scale } else { delta };
        if relative < params.tolerance {
            converged = true;
            break;
        }
    }

    let field = operator.field(&drives);
    let residual: f64 = field
        .iter()
        .zip(target_amplitude)
        .map(|(p, a)| {
            let d = p.norm() - a;
            d * d
        })
        .sum::<f64>()
        .sqrt()
        / target_norm_sq.sqrt();
    Ok(PaidDesign {
        drives,
        field,
        iterations,
        converged,
        amplitude_residual: residual,
    })
}

#[cfg(test)]
mod tests {
    use super::{focal_superposition_initial_guess, synthesize_paid, PaidParameters};
    use crate::transducers::phased_array::paid::operator::{
        PaidArraySpec, PaidFieldGrid, PropagationOperator,
    };
    use aequitas::systems::si::quantities::{Frequency, Length, Velocity};
    use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond};
    use eunomia::Complex;

    fn spec() -> PaidArraySpec {
        PaidArraySpec {
            element_count: 8,
            pitch: Length::from_unit::<Meter>(300e-6),
            element_width: Length::from_unit::<Meter>(270e-6),
            sub_elements: 15,
            frequency: Frequency::from_unit::<Hertz>(5.0e6),
            sound_speed: Velocity::from_unit::<MeterPerSecond>(1500.0),
        }
    }

    fn grid() -> PaidFieldGrid {
        PaidFieldGrid {
            origin_x: Length::from_unit::<Meter>(-2e-3),
            origin_z: Length::from_unit::<Meter>(10e-3),
            spacing: Length::from_unit::<Meter>(200e-6),
            nx: 21,
            nz: 11,
        }
    }

    #[test]
    fn paper_parameters_match_table_s_1_1() {
        let params = PaidParameters::paper();
        assert_eq!(params.lambda_smooth, 1e-2);
        assert_eq!(params.lambda_init, 1e-5);
        assert_eq!(params.lambda_var, 1e1);
        assert_eq!(params.background_weight, 0.8);
        assert_eq!(params.tolerance, 1e-7);
        assert_eq!(params.max_iterations, 10_000);
    }

    #[test]
    fn initial_guess_for_a_symmetric_arc_is_symmetric() {
        let spec = spec();
        // Shallow arc centred on the axis, bulging away from the array.
        let centerline: Vec<[f64; 2]> = (0..9)
            .map(|i| {
                let x = -1.6e-3 + 0.4e-3 * i as f64;
                [x, 14e-3 + 0.8e-3 * (x / 1.6e-3).powi(2)]
            })
            .collect();
        let weights = vec![1.0; centerline.len()];
        let guess = focal_superposition_initial_guess(&spec, &centerline, &weights, 1.0)
            .expect("initial guess");
        assert_eq!(guess.len(), spec.element_count);
        assert!(guess.iter().all(|u| u.norm().is_finite()));
        assert!(guess.iter().map(|u| u.norm_sqr()).sum::<f64>() > 0.0);
        for n in 0..spec.element_count {
            let mirror = guess[spec.element_count - 1 - n];
            assert!(
                (guess[n] - mirror).norm() <= 1e-9 * guess[n].norm().max(1.0),
                "drive {n} breaks mirror symmetry"
            );
        }
    }

    #[test]
    fn synthesis_reduces_the_amplitude_residual() {
        let spec = spec();
        let op = PropagationOperator::build(&spec, &grid()).expect("operator");
        // Exactly reachable target: the amplitude of the field of
        // focal drives aimed at the grid centre. The optimizer,
        // started from uniform drives, must fit it closely (the
        // paper's regularizers bias the solution slightly, so the
        // bound is 0.15 rather than numerical zero).
        let centre = op.point_count() / 2;
        let focal: Vec<Complex<f64>> = (0..op.element_count())
            .map(|n| op.matrix()[[centre, n]].conj())
            .collect();
        let target_field = op.field(&focal);
        let amplitude: Vec<f64> = target_field.iter().map(|p| p.norm()).collect();
        let guess = vec![Complex::new(1.0, 0.0); op.element_count()];
        let initial_field = op.field(&guess);
        let target_norm: f64 = amplitude.iter().map(|a| a * a).sum::<f64>().sqrt();
        let initial_residual: f64 = initial_field
            .iter()
            .zip(&amplitude)
            .map(|(p, a)| {
                let d = p.norm() - a;
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / target_norm;
        let design =
            synthesize_paid(&op, &amplitude, &guess, &PaidParameters::paper()).expect("design");
        assert!(design.drives.iter().all(|u| u.norm().is_finite()));
        assert!(
            design.amplitude_residual < initial_residual,
            "residual {} -> {}",
            initial_residual,
            design.amplitude_residual
        );
        assert!(
            design.amplitude_residual < 0.15,
            "residual {} for a reachable target",
            design.amplitude_residual
        );
    }

    #[test]
    fn synthesis_rejects_bad_inputs() {
        let spec = spec();
        let op = PropagationOperator::build(&spec, &grid()).expect("operator");
        let amplitude = vec![1.0; op.point_count()];
        let guess = vec![Complex::new(0.0, 0.0); op.element_count()];
        let mut params = PaidParameters::paper();
        params.lambda_smooth = -1.0;
        assert!(synthesize_paid(&op, &amplitude, &guess, &params).is_err());
        let short = vec![Complex::new(0.0, 0.0); 2];
        assert!(synthesize_paid(&op, &amplitude, &short, &PaidParameters::paper()).is_err());
        let zero_target = vec![0.0; op.point_count()];
        assert!(synthesize_paid(&op, &zero_target, &guess, &PaidParameters::paper()).is_err());
    }
}
