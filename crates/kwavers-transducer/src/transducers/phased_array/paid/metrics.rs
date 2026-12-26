//! Attainability `eta` and effort `E`: the design metrics of §2.2.
//!
//! With the SVD `H = U Sigma V^dagger` (Eq. 4), the metrics are
//!
//! ```text
//! eta = 1 - min_{p in span(U)} || |p| - a_t ||^2 / ||a_t||^2        (Eq. 9)
//! E   = sum_n |U_n^dagger p_target|^2 / sigma_n^2                  (Eq. 10)
//! ```
//!
//! The spectrum is computed from the Gram matrix `H^dagger H` with
//! the leto-ops Hermitian Jacobi eigensolver (the atlas dense-
//! factorization home): its eigenvalues are `sigma_n^2` and its
//! eigenvectors are the right singular vectors `V`, so
//! `U_n = H v_n / sigma_n` is available without forming `U`.
//! Projections use `U U^dagger p = H V Sigma^-2 V^dagger H^dagger p`.
//!
//! Numerical floor: forming the Gram matrix squares the condition
//! number, so singular values below [`SINGULAR_VALUE_FLOOR`] relative
//! to `sigma_max` are not resolvable and are excluded from the
//! projection and the effort sum. The exclusion is uniform across
//! targets on the same operator, which is the design-space comparison
//! the paper makes (§4.1–4.2); the effort differences the paper
//! reports span orders of magnitude, far above this floor.

use eunomia::Complex;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use leto::Array2;
use leto_ops::{hermitian_eigen_jacobi, HermitianEigenConfig};

use super::operator::PropagationOperator;

/// Relative singular-value floor for retained modes:
/// `sigma_n > SINGULAR_VALUE_FLOOR * sigma_max`.
pub const SINGULAR_VALUE_FLOOR: f64 = 1e-8;

/// Iteration cap for the alternating-phase attainability minimization.
/// The iteration converges linearly and slowly on near-reachable
/// targets (measured rate ~0.999 per step on the module's reachable-
/// target test), so the cap is generous; the stagnation rules below
/// stop it at a plateau long before the cap on unreachable targets.
const ATTAINABILITY_MAX_ITERATIONS: usize = 50_000;

/// Total operator-work budget for one attainability evaluation, in
/// complex multiply-accumulates (one iteration costs ~2 * M * N_e).
/// Bounds the wall time on large design grids; eta remains a
/// certified lower bound wherever the iteration stops.
const ATTAINABILITY_WORK_BUDGET: usize = 4_000_000_000;

/// Window (iterations) over which the best residual must improve by
/// more than `ATTAINABILITY_WINDOW_IMPROVEMENT` (relative) for the
/// iteration to continue.
const ATTAINABILITY_WINDOW: usize = 64;

/// Relative best-residual improvement over one window below which
/// the iteration is declared converged for reporting purposes.
const ATTAINABILITY_WINDOW_IMPROVEMENT: f64 = 1e-10;

/// Consecutive iterations without a material improvement of the best
/// residual before the attainability iteration is declared stagnant.
const ATTAINABILITY_STAGNATION_STEPS: usize = 32;

/// Relative improvement of the best residual that counts as material.
const ATTAINABILITY_MATERIAL_IMPROVEMENT: f64 = 1e-13;

/// Relative residual at which attainability is numerically exact.
const ATTAINABILITY_EXACT_RESIDUAL: f64 = 1e-12;

/// Singular spectrum of a propagation operator: singular values with
/// their right singular vectors, from the Gram eigendecomposition.
#[derive(Debug, Clone)]
pub struct PaidSpectrum {
    singular_values: Vec<f64>,
    vectors: Array2<Complex<f64>>,
    retained: usize,
}

impl PaidSpectrum {
    /// Compute the spectrum of `operator` via `H^dagger H`.
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::Numerical` if the leto-ops eigensolver
    /// fails.
    pub fn compute(operator: &PropagationOperator) -> KwaversResult<Self> {
        let h = operator.matrix();
        let ne = operator.element_count();
        let m = operator.point_count();
        // Gram matrix, upper triangle accumulated and mirrored so the
        // matrix handed to the eigensolver is exactly Hermitian.
        let mut gram = Array2::from_elem([ne, ne], Complex::new(0.0, 0.0));
        for i in 0..ne {
            for j in i..ne {
                let mut acc = Complex::new(0.0, 0.0);
                for row in 0..m {
                    acc += h[[row, i]].conj() * h[[row, j]];
                }
                gram[[i, j]] = acc;
                gram[[j, i]] = acc.conj();
            }
        }
        let result = hermitian_eigen_jacobi(
            &gram,
            HermitianEigenConfig {
                tolerance: 1e-12,
                max_iterations: 1000,
                sort_descending: true,
                estimate_condition: false,
            },
        )
        .map_err(|err| {
            KwaversError::Numerical(NumericalError::InvalidOperation(format!(
                "PAID spectrum: {err}"
            )))
        })?;
        let singular_values: Vec<f64> = result
            .eigenvalues
            .iter()
            .map(|lambda| lambda.max(0.0).sqrt())
            .collect();
        let floor = singular_values.first().copied().unwrap_or(0.0) * SINGULAR_VALUE_FLOOR;
        let retained = singular_values
            .iter()
            .filter(|sigma| **sigma > floor)
            .count();
        Ok(Self {
            singular_values,
            vectors: result.eigenvectors,
            retained,
        })
    }

    /// All singular values, descending (length `N_e`).
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Number of modes above the numerical floor.
    #[must_use]
    pub fn retained_modes(&self) -> usize {
        self.retained
    }

    /// Coefficients `c_n = v_n^dagger w` of a drive-space vector.
    fn modal_coefficients(&self, w: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let ne = w.len();
        (0..ne)
            .map(|n| {
                let mut acc = Complex::new(0.0, 0.0);
                for i in 0..ne {
                    acc += self.vectors[[i, n]].conj() * w[i];
                }
                acc
            })
            .collect()
    }

    /// Expand modal coefficients back to drive space: `u = V c`.
    fn expand(&self, coefficients: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let ne = coefficients.len();
        (0..ne)
            .map(|i| {
                let mut acc = Complex::new(0.0, 0.0);
                for n in 0..ne {
                    acc += self.vectors[[i, n]] * coefficients[n];
                }
                acc
            })
            .collect()
    }

    /// Per-mode effort contributions `|U_n^dagger p_target|^2 /
    /// sigma_n^2` over retained modes (zeros elsewhere): the
    /// quantity plotted per mode in the paper's Fig. 2(d)/(f), whose
    /// sum is the effort `E` of Eq. 10.
    #[must_use]
    pub fn effort_contributions(
        &self,
        operator: &PropagationOperator,
        target: &[Complex<f64>],
    ) -> Vec<f64> {
        let w = operator.adjoint(target);
        let coefficients = self.modal_coefficients(&w);
        (0..self.singular_values.len())
            .map(|n| {
                if n < self.retained {
                    let sigma_sq = self.singular_values[n] * self.singular_values[n];
                    coefficients[n].norm_sqr() / (sigma_sq * sigma_sq)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Minimum-norm least-squares drives for a complex target field:
    /// `u = V Sigma^+ V^dagger H^dagger p_target` over retained modes.
    #[must_use]
    pub fn min_norm_drives(
        &self,
        operator: &PropagationOperator,
        target: &[Complex<f64>],
    ) -> Vec<Complex<f64>> {
        let w = operator.adjoint(target);
        let mut coefficients = self.modal_coefficients(&w);
        for (n, coefficient) in coefficients.iter_mut().enumerate() {
            if n < self.retained {
                let sigma = self.singular_values[n];
                *coefficient /= Complex::new(sigma * sigma, 0.0);
            } else {
                *coefficient = Complex::new(0.0, 0.0);
            }
        }
        self.expand(&coefficients)
    }

    /// Orthogonal projection of a target field onto `span(U)`:
    /// `p_proj = U U^dagger p_target` (Eq. 8), computed as
    /// `H u_minnorm` so `U` is never formed.
    #[must_use]
    pub fn project(
        &self,
        operator: &PropagationOperator,
        target: &[Complex<f64>],
    ) -> Vec<Complex<f64>> {
        operator.field(&self.min_norm_drives(operator, target))
    }
}

/// Squared amplitude residual `|| |p| - a_t ||^2`.
fn amplitude_residual_sq(field: &[Complex<f64>], amplitude: &[f64]) -> f64 {
    field
        .iter()
        .zip(amplitude)
        .map(|(p, a)| {
            let d = p.norm() - a;
            d * d
        })
        .sum()
}

pub(crate) fn validate_amplitude(
    operator: &PropagationOperator,
    amplitude: &[f64],
) -> KwaversResult<f64> {
    if amplitude.len() != operator.point_count() {
        return Err(KwaversError::Numerical(NumericalError::MatrixDimension {
            operation: "PAID attainability".to_owned(),
            expected: format!("{} target samples", operator.point_count()),
            actual: format!("{} target samples", amplitude.len()),
        }));
    }
    let mut norm_sq = 0.0;
    for (m, a) in amplitude.iter().enumerate() {
        if !a.is_finite() || *a < 0.0 {
            return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
                format!("target amplitude at {m} must be finite and non-negative, got {a}"),
            )));
        }
        norm_sq += a * a;
    }
    if norm_sq <= 0.0 {
        return Err(KwaversError::Numerical(NumericalError::InvalidOperation(
            "target amplitude is identically zero; eta is undefined".to_owned(),
        )));
    }
    Ok(norm_sq)
}

/// Attainability `eta` of a target amplitude distribution (Eq. 9).
///
/// The minimum in Eq. 9 is over the nonconvex set
/// `{p in span(U)}` of the amplitude residual, so it is evaluated by
/// the alternating-phase projection the paper's own synthesis rests
/// on (§3.1.2): project the target carrying the current field phase,
/// adopt that field's phase, and repeat. Every iterate is feasible,
/// so the returned value is a lower bound on the exact Eq. 9 value
/// (the best iterate found is reported). On smooth reachable targets
/// the iteration reaches the ceiling to numerical precision (module
/// tests); on speckle-like targets with deep field nulls it can
/// stagnate above the exact minimum — measured gap 2.4e-4 in
/// relative residual on the module's pseudo-random-drive fixture,
/// asserted as a bound in the tests.
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for a length-mismatched,
/// negative, non-finite, or identically zero target.
pub fn attainability(
    operator: &PropagationOperator,
    spectrum: &PaidSpectrum,
    amplitude: &[f64],
) -> KwaversResult<f64> {
    Ok(attainability_solution(operator, spectrum, amplitude)?.eta)
}

/// The attainability-optimal phased target field: the best field
/// found by the Eq. 9 iteration, i.e. the target amplitude carrying
/// the phase that best realizes it. This is the `p_target` at which
/// Eq. 10's effort is evaluated for an amplitude target (see
/// [`effort_amplitude`]), and the per-mode effort contributions of
/// Fig. 2(d) are computed from it.
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for an invalid target (see
/// [`attainability`]).
pub fn attainability_field(
    operator: &PropagationOperator,
    spectrum: &PaidSpectrum,
    amplitude: &[f64],
) -> KwaversResult<Vec<Complex<f64>>> {
    Ok(attainability_solution(operator, spectrum, amplitude)?.field)
}

/// The best field found by the attainability iteration, with its
/// score. The field is the target carrying its attainability-optimal
/// phase — the `p_target` at which Eq. 10's effort is evaluated for
/// an amplitude target (see [`effort_amplitude`]).
struct AttainabilitySolution {
    eta: f64,
    field: Vec<Complex<f64>>,
}

fn attainability_solution(
    operator: &PropagationOperator,
    spectrum: &PaidSpectrum,
    amplitude: &[f64],
) -> KwaversResult<AttainabilitySolution> {
    let norm_sq = validate_amplitude(operator, amplitude)?;
    let zero_phase: Vec<Complex<f64>> = amplitude.iter().map(|a| Complex::new(*a, 0.0)).collect();
    let work_per_iteration = 2 * operator.point_count() * operator.element_count();
    let max_iterations = (ATTAINABILITY_WORK_BUDGET / work_per_iteration.max(1))
        .clamp(512, ATTAINABILITY_MAX_ITERATIONS);
    let mut field = spectrum.project(operator, &zero_phase);
    let mut best = amplitude_residual_sq(&field, amplitude);
    let mut best_field = field.clone();
    let mut stagnant_steps = 0_usize;
    let mut window_reference = best;
    let mut window_steps = 0_usize;
    for _ in 0..max_iterations {
        if best <= ATTAINABILITY_EXACT_RESIDUAL * norm_sq {
            break;
        }
        let phased: Vec<Complex<f64>> = field
            .iter()
            .zip(amplitude)
            .map(|(p, a)| {
                let phase = p.arg();
                Complex::new(a * phase.cos(), a * phase.sin())
            })
            .collect();
        let next = spectrum.project(operator, &phased);
        let residual = amplitude_residual_sq(&next, amplitude);
        if residual < best - ATTAINABILITY_MATERIAL_IMPROVEMENT * norm_sq {
            best = residual;
            best_field = next.clone();
            stagnant_steps = 0;
        } else {
            if residual < best {
                best = residual;
                best_field = next.clone();
            }
            stagnant_steps += 1;
        }
        field = next;
        if stagnant_steps >= ATTAINABILITY_STAGNATION_STEPS {
            break;
        }
        window_steps += 1;
        if window_steps >= ATTAINABILITY_WINDOW {
            if window_reference - best <= ATTAINABILITY_WINDOW_IMPROVEMENT * norm_sq {
                break;
            }
            window_reference = best;
            window_steps = 0;
        }
    }
    Ok(AttainabilitySolution {
        eta: (1.0 - best / norm_sq).clamp(0.0, 1.0),
        field: best_field,
    })
}

/// Effort `E` of a complex target field (Eq. 10):
/// `E = sum_n |U_n^dagger p_target|^2 / sigma_n^2` over retained
/// modes. Equivalently, `E` is the squared norm of the minimum-norm
/// drives that realize the target's projection (verified in tests).
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for a length-mismatched target.
pub fn effort(
    operator: &PropagationOperator,
    spectrum: &PaidSpectrum,
    target: &[Complex<f64>],
) -> KwaversResult<f64> {
    if target.len() != operator.point_count() {
        return Err(KwaversError::Numerical(NumericalError::MatrixDimension {
            operation: "PAID effort".to_owned(),
            expected: format!("{} target samples", operator.point_count()),
            actual: format!("{} target samples", target.len()),
        }));
    }
    // c_n = v_n^dagger H^dagger p = sigma_n (U_n^dagger p), so each
    // term of Eq. 10 is |c_n|^2 / sigma_n^4 (see
    // PaidSpectrum::effort_contributions).
    Ok(spectrum.effort_contributions(operator, target).iter().sum())
}

/// Effort of an amplitude target (Eq. 10), evaluated at the phased
/// target `p_target = a_t . exp(i phi*)` whose phase `phi*` is the
/// attainability-optimal phase from the Eq. 9 iteration — the field
/// whose realization the effort prices. Equivalently, the squared
/// norm of the minimum-norm drives producing that field.
///
/// The zero-phase reading `p_target = a_t` is *not* used: for a
/// smooth target it is meaningless. Measured on the L7-4 fixture of
/// the integration tests, the zero-phase projection of a
/// `sigma = 5 lambda` Gaussian target onto `span(U)` vanishes to
/// machine precision (`||proj||^2 / ||a_t||^2 ~ 1e-18`): a slowly
/// varying zero-phase bump is spectrally disjoint from the
/// propagating-wave field space, so its "effort" collapses to zero
/// for every smooth target regardless of shape. The paper's Fig. 2
/// effort maps vary by orders of magnitude across targets, which is
/// only consistent with the phased reading.
///
/// # Errors
///
/// Returns `KwaversError::Numerical` for an invalid target (see
/// [`attainability`]).
pub fn effort_amplitude(
    operator: &PropagationOperator,
    spectrum: &PaidSpectrum,
    amplitude: &[f64],
) -> KwaversResult<f64> {
    let solution = attainability_solution(operator, spectrum, amplitude)?;
    effort(operator, spectrum, &solution.field)
}

