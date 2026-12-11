//! Special functions for the partial-wave radiation-force machinery:
//! spherical Bessel and Hankel functions (real and complex argument),
//! fully normalised spherical harmonics, and Gauss–Legendre quadrature.
//!
//! Regular solutions use a series near zero, forward recurrence for real
//! arguments above the order, and scaled Miller descent elsewhere. The spherical Neumann
//! function $y_n$ uses upward recurrence, which is stable for $y_n$.
//! Regular derivatives use adjacent orders without dividing by the argument.
//!
//! Spherical harmonics use the fully normalised recurrence in $n$ and $m$
//! (the geodesy form), which is stable to the orders used here
//! ($n \le$ a few hundred) without factorial overflow.

use kwavers_math::fft::Complex64;

/// Spherical Bessel function of the first kind $j_n(x)$, real argument.
///
/// Returns $0$ for $n \ge 1$ at $x = 0$ and $1$ for $n = 0$.
#[must_use]
pub fn spherical_bessel_j(n: usize, x: f64) -> f64 {
    spherical_bessel_j_complex(n, Complex64::new(x, 0.0)).re
}

/// Spherical Bessel function of the first kind $j_n(z)$, complex argument.
///
/// Miller descent is normalized by the larger of the two lowest orders.
/// Their zeros interlace, so a radial node of one cannot erase the other.
#[must_use]
pub fn spherical_bessel_j_complex(n: usize, z: Complex64) -> Complex64 {
    if z == Complex64::default() {
        return Complex64::new(if n == 0 { 1.0 } else { 0.0 }, 0.0);
    }
    let radius = z.norm();
    if radius <= 0.5 {
        // j_n = z^n/(2n+1)!! times a rapidly convergent even series.
        let mut term = Complex64::new(1.0, 0.0);
        for m in 1..=n {
            term *= z / (2.0 * m as f64 + 1.0);
        }
        let mut sum = term;
        for q in 1..=12 {
            let k = 2.0 * q as f64;
            term *= -z * z / (k * (2.0 * n as f64 + k + 1.0));
            sum += term;
            if term.norm() <= f64::EPSILON * sum.norm() {
                break;
            }
        }
        return sum;
    }
    let j0 = z.sin() / z;
    if n == 0 {
        return j0;
    }
    let j1 = (j0 - z.cos()) / z;
    if n == 1 {
        return j1;
    }
    // Use forward recurrence in the oscillatory real regime or far
    // beyond the turning point where n²/|z| < 1 and error growth is bounded.
    // This also avoids a descent proportional to a very large argument.
    if radius > n as f64 && (z.im == 0.0 || radius > (n as f64).powi(2)) {
        let (mut prev, mut cur) = (j0, j1);
        for m in 1..n {
            (prev, cur) = (cur, ((2.0 * m as f64 + 1.0) / z) * cur - prev);
        }
        return cur;
    }
    if !radius.is_finite() || !j0.is_finite() || !j1.is_finite() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let start = n + 25 + radius.ceil() as usize;
    let mut next = Complex64::default();
    let mut cur = Complex64::new(1.0, 0.0);
    let mut target = Complex64::default();
    for m in (1..=start).rev() {
        if m == n {
            target = cur;
        }
        // Keep the requested order on the same scale as both anchors.
        // Leave headroom for complex division, which squares its divisor.
        if cur.re.abs().max(cur.im.abs()) > 1e100 {
            next *= 1e-100;
            cur *= 1e-100;
            target *= 1e-100;
        }
        (next, cur) = (cur, (2.0 * m as f64 + 1.0) / z * cur - next);
    }
    if j0.norm() >= j1.norm() {
        (target / cur) * j0
    } else {
        (target / next) * j1
    }
}

/// Spherical Neumann function $y_n(x)$, real argument, upward recurrence.
#[must_use]
pub fn spherical_bessel_y(n: usize, x: f64) -> f64 {
    spherical_bessel_y_complex(n, Complex64::new(x, 0.0)).re
}

/// Spherical Neumann function $y_n(z)$, complex argument, upward recurrence
/// (stable for $y_n$). Undefined at $z = 0$ (returns NaN components there).
#[must_use]
pub fn spherical_bessel_y_complex(n: usize, z: Complex64) -> Complex64 {
    if n == 0 {
        return -z.cos() / z;
    }
    let mut y_prev = -z.cos() / z; // y_0
    let mut y_cur = y_prev / z - z.sin() / z; // y_1 = -cos/z^2 - sin/z
    if n == 1 {
        return y_cur;
    }
    for m in 1..n {
        let y_next = (2.0 * m as f64 + 1.0) / z * y_cur - y_prev;
        y_prev = y_cur;
        y_cur = y_next;
    }
    y_cur
}

/// Spherical Hankel function of the first kind $h_n^{(1)}(x) = j_n + i y_n$,
/// real argument.
#[must_use]
pub fn spherical_hankel1(n: usize, x: f64) -> Complex64 {
    Complex64::new(spherical_bessel_j(n, x), spherical_bessel_y(n, x))
}

/// Derivative $j_n'(x)$ with respect to the argument (real).
#[must_use]
pub fn spherical_bessel_j_deriv(n: usize, x: f64) -> f64 {
    spherical_bessel_j_deriv_complex(n, Complex64::new(x, 0.0)).re
}

/// Derivative $y_n'(x)$ with respect to the argument (real).
#[must_use]
pub fn spherical_bessel_y_deriv(n: usize, x: f64) -> f64 {
    if n == 0 {
        return -spherical_bessel_y(1, x);
    }
    spherical_bessel_y(n - 1, x) - (n as f64 + 1.0) / x * spherical_bessel_y(n, x)
}

/// Derivative $h_n^{(1)\prime}(x)$ (real argument).
#[must_use]
pub fn spherical_hankel1_deriv(n: usize, x: f64) -> Complex64 {
    Complex64::new(
        spherical_bessel_j_deriv(n, x),
        spherical_bessel_y_deriv(n, x),
    )
}

/// Derivative $j_n'(z)$, complex argument.
#[must_use]
pub fn spherical_bessel_j_deriv_complex(n: usize, z: Complex64) -> Complex64 {
    if n == 0 {
        return -spherical_bessel_j_complex(1, z);
    }
    // The adjacent-order form also evaluates the analytic limit at z=0.
    let degree = n as f64;
    (degree * spherical_bessel_j_complex(n - 1, z)
        - (degree + 1.0) * spherical_bessel_j_complex(n + 1, z))
        / (2.0 * degree + 1.0)
}

/// Fully normalised spherical harmonic $Y_n^m(\theta, \varphi)$,
/// orthonormal on the sphere, Condon–Shortley phase:
/// $Y_n^m = \sqrt{\frac{2n+1}{4\pi}\frac{(n-m)!}{(n+m)!}}\,
/// P_n^m(\cos\theta)\,e^{im\varphi}$.
///
/// Computed by the stable three-term recurrences for the normalised
/// functions, so no factorials are ever formed.
#[must_use]
pub fn spherical_harmonic(n: usize, m: i32, theta: f64, phi: f64) -> Complex64 {
    if m < 0 {
        let pos = spherical_harmonic(n, -m, theta, phi);
        let sign = if (-m) % 2 == 0 { 1.0 } else { -1.0 };
        return sign * pos.conj();
    }
    let m = m as usize;
    debug_assert!(m <= n);
    let sin_t = theta.sin();
    let cos_t = theta.cos();
    // Diagonal: Y_m^m from Y_0^0 by the m-recurrence.
    let mut y_mm = Complex64::new(1.0 / (4.0 * std::f64::consts::PI).sqrt(), 0.0);
    for mm in 1..=m {
        // Y_m^m = -sqrt(1 + 1/(2m)) sin(theta) e^{i phi} Y_{m-1}^{m-1}
        let f = mm as f64;
        y_mm = -Complex64::from_polar((1.0 + 1.0 / (2.0 * f)).sqrt() * sin_t, phi) * y_mm;
    }
    if n == m {
        return y_mm;
    }
    // First subdiagonal: Y_{m+1}^m = sqrt(2m+3) cos(theta) Y_m^m.
    let mut y_prev = y_mm;
    let mut y_cur = Complex64::new((2.0 * m as f64 + 3.0).sqrt() * cos_t, 0.0) * y_prev;
    if n == m + 1 {
        return y_cur;
    }
    for nn in (m + 2)..=n {
        let nf = nn as f64;
        let mf = m as f64;
        let a = ((2.0 * nf - 1.0) * (2.0 * nf + 1.0) / ((nf - mf) * (nf + mf))).sqrt();
        let b = ((2.0 * nf + 1.0) * (nf + mf - 1.0) * (nf - mf - 1.0)
            / ((2.0 * nf - 3.0) * (nf - mf) * (nf + mf)))
            .sqrt();
        let y_next = Complex64::new(a * cos_t, 0.0) * y_cur - Complex64::new(b, 0.0) * y_prev;
        y_prev = y_cur;
        y_cur = y_next;
    }
    y_cur
}

/// Gauss–Legendre nodes and weights on $[-1, 1]$ for an $n$-point rule,
/// by Newton iteration on $P_n$ with the standard cosine initial guess.
#[must_use]
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut xs = vec![0.0; n];
    let mut ws = vec![0.0; n];
    for i in 0..((n + 1) / 2) {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            // P_n(x), P_n'(x) by recurrence.
            let (p, dp) = legendre_and_deriv(n, x);
            let dx = p / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let (_, dp) = legendre_and_deriv(n, x);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        xs[i] = -x;
        xs[n - 1 - i] = x;
        ws[i] = w;
        ws[n - 1 - i] = w;
    }
    (xs, ws)
}

/// Legendre polynomial $P_n(x)$ and its derivative, by recurrence.
fn legendre_and_deriv(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let mut p_prev = 1.0;
    let mut p_cur = x;
    if n == 1 {
        return (p_cur, 1.0);
    }
    for k in 2..=n {
        let kf = k as f64;
        let p_next = ((2.0 * kf - 1.0) * x * p_cur - (kf - 1.0) * p_prev) / kf;
        p_prev = p_cur;
        p_cur = p_next;
    }
    let dp = n as f64 * (x * p_cur - p_prev) / (x * x - 1.0);
    (p_cur, dp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn bessel_j_known_values() {
        // j_0(x) = sin x / x ; j_1(x) = sin x / x^2 - cos x / x
        let x = 1.7;
        assert!(approx(spherical_bessel_j(0, x), x.sin() / x, 1e-13));
        assert!(approx(
            spherical_bessel_j(1, x),
            x.sin() / (x * x) - x.cos() / x,
            1e-13
        ));
        // Reference values (scipy.special.spherical_jn):
        // j_2(1) = 0.06203505201137... ; j_5(3) = 0.01639748095599...
        assert!(approx(
            spherical_bessel_j(2, 1.0),
            0.062_035_052_011_4,
            1e-12
        ));
        assert!(approx(spherical_bessel_j(5, 3.0), 0.016_397_480_956, 1e-12));
        // Wronskian-related recurrence identity j_{n-1} + j_{n+1} = (2n+1) j_n / x
        for n in 1..8 {
            let lhs = spherical_bessel_j(n - 1, 2.3) + spherical_bessel_j(n + 1, 2.3);
            let rhs = (2 * n + 1) as f64 * spherical_bessel_j(n, 2.3) / 2.3;
            assert!(approx(lhs, rhs, 1e-11), "n={n}");
        }
    }

    #[test]
    fn bessel_y_known_values() {
        let x = 2.3;
        assert!(approx(spherical_bessel_y(0, x), -x.cos() / x, 1e-13));
        // Wronskian: j_n y_n' - j_n' y_n = 1 / x^2
        for n in 0..6 {
            let w = spherical_bessel_j(n, x) * spherical_bessel_y_deriv(n, x)
                - spherical_bessel_j_deriv(n, x) * spherical_bessel_y(n, x);
            assert!(approx(w, 1.0 / (x * x), 1e-10), "n={n} w={w}");
        }
    }

    #[test]
    fn bessel_j_complex_matches_real_on_axis() {
        for n in 0..8 {
            let c = spherical_bessel_j_complex(n, Complex64::new(3.1, 0.0));
            assert!(approx(c.re, spherical_bessel_j(n, 3.1), 1e-12));
            assert!(approx(c.im, 0.0, 1e-12));
        }
        // Complex argument with absorption sign: j_0(z) = sin z / z
        let z = Complex64::new(1.3, 0.4);
        let expect = z.sin() / z;
        let got = spherical_bessel_j_complex(0, z);
        assert!((got - expect).norm() < 1e-12);
    }

    #[test]
    fn harmonics_known_values() {
        let inv_sqrt_4pi = 1.0 / (4.0 * std::f64::consts::PI).sqrt();
        let y00 = spherical_harmonic(0, 0, 1.1, 2.0);
        assert!((y00 - inv_sqrt_4pi).norm() < 1e-14);
        // Y_1^0 = sqrt(3/(4 pi)) cos(theta)
        let th = 0.7;
        let y10 = spherical_harmonic(1, 0, th, 0.3);
        assert!((y10.re - (3.0 / (4.0 * std::f64::consts::PI)).sqrt() * th.cos()).abs() < 1e-13);
        // Y_1^1 = -sqrt(3/(8 pi)) sin(theta) e^{i phi}
        let y11 = spherical_harmonic(1, 1, th, 0.3);
        let expect =
            -Complex64::from_polar((3.0 / (8.0 * std::f64::consts::PI)).sqrt() * th.sin(), 0.3);
        assert!((y11 - expect).norm() < 1e-13);
        // Y_2^0 = sqrt(5/(16 pi)) (3 cos^2 - 1)
        let y20 = spherical_harmonic(2, 0, th, 1.9);
        let expect20 =
            (5.0 / (16.0 * std::f64::consts::PI)).sqrt() * (3.0 * th.cos().powi(2) - 1.0);
        assert!((y20.re - expect20).abs() < 1e-13);
    }

    #[test]
    fn harmonics_orthonormality() {
        // int |Y_n^m|^2 dOmega = 1 by Gauss quadrature
        let (xs, ws) = gauss_legendre(48);
        let nphi = 48;
        for (n, m) in [(0, 0), (1, 1), (3, 2), (7, 5), (12, 0)] {
            let mut acc = 0.0;
            for (i, &x) in xs.iter().enumerate() {
                let theta = x.acos();
                for j in 0..nphi {
                    let phi = 2.0 * std::f64::consts::PI * j as f64 / nphi as f64;
                    let y = spherical_harmonic(n, m, theta, phi);
                    acc += ws[i] * (2.0 * std::f64::consts::PI / nphi as f64) * y.norm_sqr();
                }
            }
            assert!((acc - 1.0).abs() < 1e-9, "n={n} m={m} acc={acc}");
        }
    }

    #[test]
    fn gauss_legendre_exact_for_polynomials() {
        let (xs, ws) = gauss_legendre(6);
        // int_{-1}^{1} x^4 dx = 2/5 ; int x^9 = 0
        let s4: f64 = xs.iter().zip(&ws).map(|(x, w)| w * x.powi(4)).sum();
        let s9: f64 = xs.iter().zip(&ws).map(|(x, w)| w * x.powi(9)).sum();
        assert!((s4 - 0.4).abs() < 1e-13);
        assert!(s9.abs() < 1e-13);
    }
}
