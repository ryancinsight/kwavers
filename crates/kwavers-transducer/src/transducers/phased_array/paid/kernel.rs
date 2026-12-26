//! Cylindrical Bessel kernel for the 2D Green's function of Eq. 3.
//!
//! The propagation kernel of Schoen Jr et al. (arXiv:2612.23400, Eq. 3) is
//! the Hankel function of the first kind,
//!
//! ```text
//! H_0^{(1)}(x) = J_0(x) + i Y_0(x).
//! ```
//!
//! `J_0` is consumed from the atlas special-functions home
//! (`leto_ops::j0`). The pinned `leto-ops` (0.52) exports no cylindrical
//! `Y_0`, so [`bessel_y0`] is an interim local evaluation pending the
//! leto-ops SSOT cylindrical Bessel pair (the same migration tracked for
//! the spherical pair by kwavers #2076). It is validated against 30-digit
//! mpmath references in this module's tests: the Hankel asymptotic
//! expansion with optimal truncation used for `x >= 8` agrees with the
//! references to <= 5.2e-10 at the join and to machine precision for
//! `x >= 16`; the DLMF series used for `x < 8` carries the `J_0` fit
//! error noted below through its logarithmic term.
//!
//! Accuracy budget: `leto_ops::j0` at this pin is the Numerical Recipes
//! rational fit (absolute error ~1e-8, locally ~1e-6 near `x = 8`), so
//! kernel entries inherit that ceiling until the SSOT upgrade lands;
//! the design metrics of `super::metrics` are insensitive at that level.

use eunomia::Complex;

/// Euler–Mascheroni constant, for the small-argument `Y_0` series.
const EULER_GAMMA: f64 = 0.5772156649015329;

/// Crossover between the `Y_0` series and asymptotic branches.
const Y0_ASYMPTOTIC_MIN: f64 = 8.0;

/// Hankel function of the first kind of order zero, `H_0^{(1)}(x)`.
///
/// This is the 2D Helmholtz Green's-function kernel of Eq. 3 up to the
/// paper's `i/4` factor, which the operator applies.
///
/// # Panics
///
/// Does not panic; returns NaN components for `x <= 0` or non-finite `x`
/// (the Green's function is singular at the origin, and callers must keep
/// field points off the aperture — see `super::operator`).
#[must_use]
pub fn hankel1_0(x: f64) -> Complex<f64> {
    Complex::new(leto_ops::j0(x), bessel_y0(x))
}

/// Bessel function of the second kind of order zero, `Y_0(x)`, `x > 0`.
///
/// Interim local evaluation (see the module note): DLMF 10.8 series
/// for `x < 8`,
///
/// ```text
/// Y_0(x) = (2/pi) [ (ln(x/2) + gamma) J_0(x)
///                  - sum_{k>=1} (-1)^k H_k ((x/2)^2)^k / (k!)^2 ],
/// ```
///
/// and the Hankel asymptotic expansion with optimal truncation for
/// `x >= 8`. Returns NaN for `x <= 0` or non-finite `x`.
#[must_use]
pub fn bessel_y0(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    if x < Y0_ASYMPTOTIC_MIN {
        y0_series(x)
    } else {
        y0_asymptotic(x)
    }
}

/// DLMF series for `Y_0` (converges for all `x`, used for `x < 8` where
/// cancellation in `f64` costs at most ~2 digits).
fn y0_series(x: f64) -> f64 {
    let t = (0.5 * x) * (0.5 * x);
    // mag_k = t^k / (k!)^2 by recurrence; the sum accumulates (-1)^k H_k mag_k.
    let mut mag = 1.0_f64;
    let mut harmonic = 0.0_f64;
    let mut sum = 0.0_f64;
    for k in 1..=200_usize {
        let kf = k as f64;
        mag *= t / (kf * kf);
        harmonic += 1.0 / kf;
        let term = if k % 2 == 0 {
            harmonic * mag
        } else {
            -harmonic * mag
        };
        sum += term;
        if mag.abs() < 1e-18 {
            break;
        }
    }
    let log_term = (0.5 * x).ln() + EULER_GAMMA;
    (2.0 / std::f64::consts::PI) * (log_term * leto_ops::j0(x) - sum)
}

/// Hankel asymptotic expansion for `Y_0` with optimal truncation.
///
/// With `chi = x - pi/4` and the Hankel coefficients
/// `a_k = prod_{j<=k} (2j-1)^2 / (k! 8^k)`:
///
/// ```text
/// Y_0(x) ~ sqrt(2/(pi x)) [ P(x) sin(chi) - Q(x) cos(chi) ],
/// P = sum_k (-1)^k a_{2k} / x^{2k},  Q = sum_k (-1)^k a_{2k+1} / x^{2k+1}.
/// ```
///
/// Each sum is truncated just before its terms start to grow (the
/// asymptotic optimum).
fn y0_asymptotic(x: f64) -> f64 {
    // terms[k] = a_k / x^k by recurrence: a_k/a_{k-1} = (2k-1)^2 / (8k).
    let mut terms: Vec<f64> = Vec::with_capacity(64);
    terms.push(1.0);
    let mut term = 1.0_f64;
    for k in 1..400_usize {
        let kf = k as f64;
        term *= ((2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (8.0 * kf * x);
        terms.push(term);
        if term.abs() < 1e-19 {
            break;
        }
    }
    let p = asymptotic_sum(&terms, 0);
    let q = asymptotic_sum(&terms, 1);
    let chi = x - std::f64::consts::FRAC_PI_4;
    (2.0 / (std::f64::consts::PI * x)).sqrt() * (p * chi.sin() - q * chi.cos())
}

/// Sum `(-1)^k terms[start + 2k]` with optimal truncation (stop before
/// the first term that grows relative to its predecessor).
fn asymptotic_sum(terms: &[f64], start: usize) -> f64 {
    let mut sum = 0.0_f64;
    let mut previous = f64::INFINITY;
    let mut k = 0_usize;
    while start + 2 * k < terms.len() {
        let magnitude = terms[start + 2 * k].abs();
        if k > 0 && magnitude > previous {
            break;
        }
        sum += if k % 2 == 0 {
            terms[start + 2 * k]
        } else {
            -terms[start + 2 * k]
        };
        previous = magnitude;
        k += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::{bessel_y0, hankel1_0};

    /// 30-digit mpmath references (J_0, Y_0). The literals carry
    /// the references' full precision (f64 keeps what it can),
    /// hence the excessive-precision allow.
    #[allow(clippy::excessive_precision)]
    const REFERENCES: [(f64, f64, f64); 16] = [
        (0.1, 0.99750156206604003, -1.5342386513503668),
        (0.5, 0.9384698072408129, -0.44451873350670656),
        (1.0, 0.76519768655796655, 0.088256964215676958),
        (2.0, 0.22389077914123567, 0.51037567264974512),
        (4.0, -0.39714980986384737, -0.016940739325064992),
        (6.0, 0.15064525725099693, -0.28819468398157915),
        (7.9, 0.19436184484127824, 0.20652094814437577),
        (8.0, 0.17165080713755391, 0.22352148938756622),
        (10.0, -0.24593576445134834, 0.055671167283599391),
        (12.0, 0.047689310796833537, -0.22523731263436143),
        (20.0, 0.16702466434058315, 0.062640596809383831),
        (50.0, 0.055812327669251815, -0.098064995470077079),
        (100.0, 0.019985850304223122, -0.077244313365083152),
        (500.0, -0.034100556880731998, 0.010506708739831374),
        (1000.0, 0.024786686152420175, 0.0047159179776228134),
        (1400.0, -0.0076120069693726286, -0.019919481161207435),
    ];

    #[test]
    fn bessel_y0_matches_mpmath_references() {
        for (x, _j0, y0) in REFERENCES {
            let got = bessel_y0(x);
            assert!((got - y0).abs() <= 1e-8, "Y0({x}) = {got}, reference {y0}");
        }
    }

    #[test]
    fn hankel1_0_matches_mpmath_references() {
        for (x, j0, y0) in REFERENCES {
            let got = hankel1_0(x);
            // Real part inherits the pinned leto-ops j0 fit accuracy.
            assert!(
                (got.re - j0).abs() <= 1e-5,
                "Re H({x}) = {}, reference {j0}",
                got.re
            );
            assert!(
                (got.im - y0).abs() <= 1e-8,
                "Im H({x}) = {}, reference {y0}",
                got.im
            );
        }
    }

    #[test]
    fn bessel_y0_rejects_non_positive_arguments() {
        assert!(bessel_y0(0.0).is_nan());
        assert!(bessel_y0(-1.0).is_nan());
        assert!(bessel_y0(f64::NAN).is_nan());
    }
}
